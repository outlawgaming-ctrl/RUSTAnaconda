//! The title's graphics device (§5 step 3): the console's device-creation call gives a
//! device object so the title's start-up gets past device creation and a
//! run shows, method by method, what the translator must serve first.
//!
//! Every object serves `AddRef`/`Release`. A resource counts its
//! references in its record, and after its last release a committed one's
//! record and memory go once the host GPU is done with it; a resource over
//! title memory is kept (docs/shader-draw-form.md §12.4 step 66). Every
//! other object lives as long as the process. The device serves the
//! creations the first runs showed, at the PC device's slots where their
//! arguments match its shape:
//! `CreateCommandQueue` (slot 8), `CreateCommandAllocator` (9) and
//! `CreateFence` (36); and slot 48, which the console's device uses as
//! another queue creation with the queue interface. Each gives a new object
//! of its kind. Run 25's call sites showed two more: slot 26 is
//! `GetCustomHeapProperties`, and slot 73 the console's command list
//! creation, which takes a 16-byte description. A command list serves
//! `Close` (slot 9), its reset (slot 139) and, while lists are recorded,
//! the state methods of the `list` module; the queue then serves its
//! execute (slot 35, the `queue` module) and the device its buffer or
//! texture view at an address (slot 70, the `view` module). Run 26's showed slots 78 and 79
//! set the frame interval and schedule frame events; both are taken. Run
//! 27's showed slot 15 is
//! `GetDescriptorHandleIncrementSize`, as on the PC. Run 30's showed slot
//! 133 makes a resource at an address; a resource serves `Map`, `Unmap` and
//! `GetGPUVirtualAddress` (slots 8, 9 and 11). Run 32's showed slot 14 is
//! `CreateDescriptorHeap`, as on the PC; a heap serves its description and
//! start handles (slots 8 to 10). Run 34's showed slot 127 makes a
//! committed resource and slot 25 is `GetResourceAllocationInfo` (buffer
//! first). Run 35's showed slots 16, 39 and 41 make root signatures, query
//! heaps and command signatures, and slot 74 registers a physical-page
//! range. Run 37's showed slot 27 is the PC's `CreateCommittedResource`;
//! the console's texture computer (`XGCreateTextureComputer`) gives an
//! object whose slot 8 copies into a subresource; run 47's showed its slot
//! 10 is D3D12's `GetResourceTiling` without the resource, answered for
//! textures in the 64 KiB tile mode (layout 0x10a). Run 39's showed slot 108
//! is `GetResourceAllocationInfo1` (buffer first). Every other method of every object is counted, and
//! its first calls are named on stderr with their arguments (the `trace`
//! module).
//!
//! The console's graphics objects keep their reference count in the object
//! itself, which the title's inline `AddRef` and `Release` change directly,
//! so each object holds zeroed room for such fields after its vtable.

pub use capture::capture_frames;
pub use memory_line::{memory_line_every, MemoryLineWriter};

use crate::shaders;
use crate::title_time::{timed, Work};
use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_memory::list::indirect::Writer;
use anaconda_memory::list::table::{TargetCounts, WriteTargets};
use anaconda_memory::sections::{run_sections, Access};
use anaconda_native::{with_run, HostTable, RunContext};
use anaconda_pipeline::root_signature::RootLayout;
use anaconda_texture::format::texel;
use anaconda_texture::{
    Description, Layout, Rows, Tiles, DESCRIPTION_BYTES, ROWS_MODE, TILES_64K_MODE,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock, RwLockReadGuard};
use std::time::{Duration, Instant};

mod capture;
mod list;
mod memory_line;
mod pages;
mod queue;
mod trace;
mod view;

const S_OK: u32 = 0;
const E_NOTIMPL: u32 = 0x8000_4001;
const E_POINTER: u32 = 0x8000_4003;
const E_INVALIDARG: u32 = 0x8007_0057;
const E_OUTOFMEMORY: u32 = 0x8007_000e;

/// Vtable slots, `IUnknown`'s three included: more than the console's
/// device interfaces have, so a call past their end still lands here.
const SLOTS: usize = 256;

/// Bytes of the title's creation parameters named on stderr.
const PARAMETER_BYTES: usize = 64;
/// Bytes of a command queue's description (`D3D12_COMMAND_QUEUE_DESC`).
const QUEUE_DESC_BYTES: usize = 16;
/// Bytes of the console's command list description, as the title's call
/// site fills it.
const LIST_DESC_BYTES: usize = 16;

/// The kinds of object, by index: their names on stderr.
const KINDS: [&str; 12] = [
    "device",
    "command queue",
    "command allocator",
    "fence",
    "command list",
    "resource",
    "descriptor heap",
    "root signature",
    "command signature",
    "query heap",
    "texture computer",
    "pipeline state",
];
const DEVICE_KIND: usize = 0;
const QUEUE_KIND: usize = 1;
const ALLOCATOR_KIND: usize = 2;
const FENCE_KIND: usize = 3;
const LIST_KIND: usize = 4;
const RESOURCE_KIND: usize = 5;
const HEAP_KIND: usize = 6;
const ROOT_SIGNATURE_KIND: usize = 7;
const COMMAND_SIGNATURE_KIND: usize = 8;
const QUERY_HEAP_KIND: usize = 9;
const TEXTURE_COMPUTER_KIND: usize = 10;
const PIPELINE_KIND: usize = 11;

/// `AddRef` and `Release` on every object.
const ADD_REF: usize = 1;
const RELEASE: usize = 2;
/// The device's creations.
const CREATE_COMMAND_QUEUE: usize = 8;
const CREATE_COMMAND_ALLOCATOR: usize = 9;
const CREATE_FENCE: usize = 36;
const GET_CUSTOM_HEAP_PROPERTIES: usize = 26;
/// The console's command list creation: `(desc, allocator, state, riid,
/// out)`, as the title's call site passes them.
const CREATE_COMMAND_LIST_X: usize = 73;
/// The console's resource creation at a given address, from run 30's call
/// site: `(address, desc, state, clear value, riid, out)`, the description
/// a `D3D12_RESOURCE_DESC`.
const CREATE_RESOURCE_AT_ADDRESS: usize = 133;
/// The console's committed resource creation, from run 34's call site,
/// in the PC's `CreateCommittedResource3` shape: `(heap properties, heap
/// flags, desc, layout, clear value, protected session, castable format
/// count, castable formats, riid, out)`.
const CREATE_COMMITTED_RESOURCE: usize = 127;
/// The PC's `CreateCommittedResource(heap properties, heap flags, desc,
/// state, clear value, riid, out)`, at the PC's slot (run 37: a readback
/// buffer).
const CREATE_COMMITTED_RESOURCE_PC: usize = 27;
/// A texture computer's copy of linear data into one subresource (run 37's
/// call site): `(destination, plane, subresource, source, row pitch, slice
/// pitch)`.
const COPY_INTO_SUBRESOURCE: usize = 8;
/// A texture computer's tiled-resource query (run 47's call site): D3D12's
/// `GetResourceTiling` without its resource, `(tile count, packed mips,
/// tile shape, subresource count (in and out), first subresource,
/// subresource tilings)`.
const GET_RESOURCE_TILING: usize = 10;
/// A texture computer's byte offset of a texel (run 83's call site,
/// title+0x5151c90): the title adds the answer to the texture's base and
/// reads the texel there, so the answer is an offset, never an HRESULT.
const TEXEL_OFFSET: usize = 6;
/// A texture computer's layout query, `(this, buffer)` (static 97: two call
/// sites, title+0x5121a84 and title+0x979c9f, each with a 0x1b40-byte stack
/// buffer and the result unused). The kind has no `QueryInterface`, so
/// this is the slot `kind_vtable` gives `RELEASE`; slot 1 is the release.
const RESOURCE_LAYOUT: usize = 2;
/// The layout buffer: a 0x18-byte header, then 4 plane records of 0x6c8
/// bytes, each a 0x38-byte header and 15 mip entries of 0x70 (static 97).
const LAYOUT_PLANES: usize = 0x18;
const LAYOUT_PLANE_BYTES: usize = 0x6c8;
const LAYOUT_MIPS: usize = 0x38;
const LAYOUT_MIP_BYTES: usize = 0x70;
const LAYOUT_MIP_COUNT: usize = 15;
const LAYOUT_BYTES: usize = LAYOUT_PLANES + 4 * LAYOUT_PLANE_BYTES;
/// `GetResourceAllocationInfo(visible mask, count, descs)`, buffer first
/// (run 34's call site).
const GET_RESOURCE_ALLOCATION_INFO: usize = 25;
/// `GetResourceAllocationInfo1(visible mask, count, descs, info)`, buffer
/// first (run 39's call site).
const GET_RESOURCE_ALLOCATION_INFO1: usize = 108;
/// From run 35's call sites, in the PC's shapes: `CreateRootSignature(node
/// mask, bytes, size, riid, out)`, `CreateQueryHeap(desc, riid, out)` and
/// `CreateCommandSignature(desc, root signature, riid, out)`.
const CREATE_ROOT_SIGNATURE: usize = 16;
const CREATE_QUERY_HEAP: usize = 39;
const CREATE_COMMAND_SIGNATURE: usize = 41;
/// The console's registration of a physical-page range with the device,
/// from run 35's call site: `(address, page count, out)`. The title breaks
/// when it fails.
const REGISTER_PAGE_RANGE: usize = 74;
/// A resource's `Map`, `Unmap`, `GetDesc` and `GetGPUVirtualAddress`, as
/// on the PC.
const MAP: usize = 8;
const UNMAP: usize = 9;
const GET_RESOURCE_DESC: usize = 10;
const GET_GPU_VIRTUAL_ADDRESS: usize = 11;
/// A fence's `GetCompletedValue` and `Signal(value)`, as on the PC, and the
/// console's address of its completed value (run 40: the title's fence wait
/// reads the value through it and compares its low 56 bits).
const GET_COMPLETED_VALUE: usize = 8;
const FENCE_SIGNAL: usize = 10;
const COMPLETED_VALUE_ADDRESS: usize = 12;
/// A queue's `Signal(fence, value)`, `Wait(fence, value)` and
/// `GetTimestampFrequency(out)`: the PC's slots 14 to 16, two on (run 40).
const QUEUE_SIGNAL: usize = 16;
const QUEUE_WAIT: usize = 17;
const GET_TIMESTAMP_FREQUENCY: usize = 18;
/// The console queue's execute, `(u32 count, *const *list, u64 frame
/// token, u32 flags)` (run 78; the `queue` module).
const EXECUTE_COMMAND_LISTS: usize = 35;
/// The console device's buffer or texture view at an address, `(*const resource
/// description, *const view description, *mut descriptor)` (run 78; the
/// `view` module).
const CREATE_VIEW_AT_ADDRESS: usize = 70;
/// The console device's `CreateShaderResourceView(resource, *const
/// D3D12_SHADER_RESOURCE_VIEW_DESC, CPU handle)`, at the PC's slot (run
/// 132; the `view` module).
const CREATE_SHADER_RESOURCE_VIEW: usize = 18;
/// The console device's `CreateUnorderedAccessView(resource, counter
/// resource, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, CPU handle)`, at the
/// PC's slot (run 225; the `view` module).
const CREATE_UNORDERED_ACCESS_VIEW: usize = 19;
/// The PC's `CreateConstantBufferView(*const description, CPU handle)`
/// slot, not served: an unserved call is noted by its handle (the `view`
/// module; docs/shader-draw-form.md §12.4 step 40).
const CREATE_CONSTANT_BUFFER_VIEW: usize = 17;
/// The PC's `CopyDescriptorsSimple(count, destination, source, heap
/// type)` slot, not served: an unserved call is noted by its destinations
/// (the `view` module; docs/shader-draw-form.md §12.4 step 40).
const COPY_DESCRIPTORS_SIMPLE: usize = 24;
/// The console device's `CreateRenderTargetView(resource, *const
/// D3D12_RENDER_TARGET_VIEW_DESC, CPU handle)`, at the PC's slot (run 86;
/// the `view` module).
const CREATE_RENDER_TARGET_VIEW: usize = 20;
/// The console device's `CreateDepthStencilView(resource, *const
/// D3D12_DEPTH_STENCIL_VIEW_DESC, CPU handle)`, at the PC's slot (run 86;
/// the `view` module).
const CREATE_DEPTH_STENCIL_VIEW: usize = 21;
/// A console device method that gives an object (run 40's call site:
/// `(0, 0, 0, 2, out)`); the title breaks when it fails.
const DEVICE_80: usize = 80;
/// The console's pipeline-state creations, from run 41's call sites: a
/// description `(desc, 0, 0, riid, out)`, and the PC's stream form
/// `(&{size, stream}, riid, out)`. The title's pipeline cache reads the
/// objects they give.
const CREATE_PIPELINE_STATE: usize = 62;
const CREATE_PIPELINE_STATE_STREAM: usize = 86;
/// A console command list method the title breaks on when it fails (run
/// 40), called where the PC resets a list.
const LIST_RESET_X: usize = 139;
/// Bytes of the console's pipeline description named on stderr (run 41's
/// call site fills 0x38).
pub(crate) const PIPELINE_DESC_BYTES: usize = 0x38;
/// Bytes of a `D3D12_RESOURCE_DESC`.
const RESOURCE_DESC_BYTES: usize = crate::footprint::DESC_BYTES;
/// `CreateDescriptorHeap(desc, riid, out)`, as on the PC (run 32).
const CREATE_DESCRIPTOR_HEAP: usize = 14;
/// A descriptor heap's `GetDesc` and handles for its start, as on the PC.
const GET_DESC: usize = 8;
const GET_CPU_START: usize = 9;
const GET_GPU_START: usize = 10;
/// A command list's `Close`.
const CLOSE: usize = 9;
/// List methods served (docs/shader-draw-form.md §9.2): run 62 settled each
/// signature and run 63, run 68 or run 69 read each call site.
/// `DrawInstanced(u32 vertices, u32 instances, u32 start vertex, u32 start
/// instance)` (run 69).
const DRAW_INSTANCED: usize = trace::DRAW_LIKE;
/// `DrawIndexedInstanced(u32 indices, u32 instances, u32 start index, i32
/// base vertex, u32 start instance)` (run 83).
const DRAW_INDEXED_INSTANCED: usize = 13;
/// `Dispatch(u32 x, u32 y, u32 z)` (run 78).
const DISPATCH: usize = 14;
/// `CopyBufferRegion(dst, u64 dst offset, src, u64 src offset, u64
/// bytes)`, as on the PC; every call run 143 logged copies between two
/// buffers over title memory.
const COPY_BUFFER_REGION: usize = 15;
/// `IASetIndexBuffer(*const D3D12_INDEX_BUFFER_VIEW)` (run 83).
const IA_SET_INDEX_BUFFER: usize = trace::INDEX_BUFFER_LIKE;
/// `IASetPrimitiveTopology(u32 topology)` (run 78).
const IA_SET_PRIMITIVE_TOPOLOGY: usize = 20;
/// `RSSetViewports(u32 count, *const D3D12_VIEWPORT)`.
const RS_SET_VIEWPORTS: usize = 21;
/// `RSSetScissorRects(u32 count, *const RECT)`.
const RS_SET_SCISSOR_RECTS: usize = 22;
/// `OMSetBlendFactor(*const [f32; 4])`.
const OM_SET_BLEND_FACTOR: usize = 23;
/// `SetPipelineState(pipeline object)`.
const SET_PIPELINE_STATE: usize = 25;
/// A u32 state outside the pipeline, read as the stencil reference
/// (`OMSetStencilRef`, run 92's call-site read).
const OM_SET_STENCIL_REF: usize = 24;
/// `ResourceBarrier(u32 count, *const D3D12_RESOURCE_BARRIER)`, as on the
/// PC: each of the 14 call sites read passes one unordered access barrier on
/// a null resource, as did the 24 calls runs 327, 329 and 330 logged.
const RESOURCE_BARRIER: usize = 26;
/// `BeginQuery(query heap, type, u32 index)`, PC slot 52 (run 334).
const BEGIN_QUERY: usize = 28;
/// `EndQuery(query heap, type, u32 index)`, PC slot 53 (run 334).
const END_QUERY: usize = 29;
/// `ResolveQueryData(query heap, type, u32 start, u32 count, buffer, u64
/// offset)`, PC slot 54 (run 334).
const RESOLVE_QUERY_DATA: usize = 30;
/// The slots whose unserved calls leave their list unmarked: no draw,
/// clear or copy depends on a query, and what a refused one leaves behind
/// is a result not known (docs/shader-draw-form.md §12.4 step 126).
const QUERY_SLOTS: [usize; 3] = [BEGIN_QUERY, END_QUERY, RESOLVE_QUERY_DATA];
/// Depth bounds, two floats in xmm1 and xmm2 (run 92).
const SET_DEPTH_BOUNDS: usize = 70;
/// A console-only bit of the bound pipeline, in edx (run 92).
const SET_PIPELINE_BIT: usize = 75;
/// Three console-only state bytes: edx, and an 8-byte struct of two u32 at
/// r8 (run 92).
const SET_STATE_BYTES: usize = 126;
/// A console-only on/off pair, `(2, 1)` before and `(2, 0)` after three
/// or more `ClearRenderTargetView` calls in a row (run 195's call site).
const CLEAR_BRACKET: usize = 101;
/// A console-only 64-bit mask in rdx, all ones by default (run 92).
const SET_SAMPLE_MASK: usize = 142;
/// `IASetVertexBuffers(u32 start, u32 count, *const
/// D3D12_VERTEX_BUFFER_VIEW)`, PC slot 44 (run 69).
const IA_SET_VERTEX_BUFFERS: usize = 48;
/// `OMSetRenderTargets(u32 count, *const CPU handle, BOOL single range,
/// *const CPU handle or null)`, PC slot 46.
const OM_SET_RENDER_TARGETS: usize = 50;
/// `SetDescriptorHeaps(u32 count, *const *heap)`, PC slot 28 (run 68).
const SET_DESCRIPTOR_HEAPS: usize = 32;
/// `SetComputeRootSignature(root signature object)`, PC slot 29 (run 68).
const SET_COMPUTE_ROOT_SIGNATURE: usize = 33;
/// `SetGraphicsRootSignature(root signature object)`, PC slot 30 (run 68).
const SET_GRAPHICS_ROOT_SIGNATURE: usize = 34;
/// `SetGraphicsRoot32BitConstants(u32 index, u32 count, *const u32, u32
/// offset)`, PC slot 36 (run 83).
const SET_GRAPHICS_ROOT_32BIT_CONSTANTS: usize = 40;
/// `SetComputeRoot32BitConstants(u32 index, u32 count, *const u32, u32
/// offset)`, PC slot 35: run 182 logged 227 calls from frame 537, from two
/// call sites, each at offset 0.
const SET_COMPUTE_ROOT_32BIT_CONSTANTS: usize = 39;
/// `SetComputeRootDescriptorTable(u32 index, u64 GPU descriptor handle)`,
/// PC slot 31 (run 78).
const SET_COMPUTE_ROOT_DESCRIPTOR_TABLE: usize = 35;
/// `SetGraphicsRootDescriptorTable(u32 index, u64 GPU descriptor handle)`,
/// PC slot 32 (run 108).
const SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE: usize = 36;
/// A graphics root view, `(u32 index, u64 GPU virtual address)` (run 78).
const SET_GRAPHICS_ROOT_VIEW: usize = 44;
/// `ClearRenderTargetView(CPU handle, *const [f32; 4], u32 rects, *const
/// RECT)`, PC slot 48 (run 68).
const CLEAR_RENDER_TARGET_VIEW: usize = 52;
/// `ClearDepthStencilView(CPU handle, flags, f32 depth, u8 stencil, u32
/// rects, *const RECT)`, PC slot 47: the depth is in xmm3, so the fourth
/// word is a leftover (run 184).
const CLEAR_DEPTH_STENCIL_VIEW: usize = 51;
/// A value write, `(u64 address, u32 value, u32 0, stack dword 0)`: the
/// queue writes the 32-bit value to the address when the list is executed
/// (run 88). PC candidate by meaning, not by slot: `WriteBufferImmediate`
/// (PC slot 66).
const WRITE_VALUE: usize = 71;
/// A timestamp written to memory, `(u64 address, 0, 0, stack 1)`: the
/// title's timestamp query path, which makes no query heap (run 177's call
/// site, title+0x2482ae0). The queue writes it at the execute.
const WRITE_TIMESTAMP: usize = 72;
/// `CopyTextureRegion(*const dst location, u32 x, y, z, *const src
/// location, *const box)`, PC slot 16 (run 334, title+0x4f49be).
const COPY_TEXTURE_REGION: usize = 85;
/// `CopyResource(dst, src)`, PC slot 17 (run 334, title+0x4f4b52).
const COPY_RESOURCE: usize = 86;
/// A wait on a 64-bit value in memory, `(u64 address, u32 compare, u64
/// value, stack 1)`, compare 7 (greater or equal) at its one call site
/// (run 177, title+0x2484ad0): the title's CPU writes the value it waits
/// for just before.
const WAIT_MEMORY: usize = 74;
/// The enhanced barrier, `(u32 group count, *const D3D12_BARRIER_GROUP)`,
/// read from its call site's registers (run 68, run 78) and its logged
/// records (run 86); run 88 read the record shape at both call sites.
const BARRIER: usize = 146;
/// `ExecuteIndirect(command signature, u32 max commands, argument buffer,
/// u64 argument offset, count buffer, u64 count offset)`, PC slot 59: every
/// call run 182 logged passes these six words, one command and no count
/// buffer.
const EXECUTE_INDIRECT: usize = 61;
/// `DispatchMesh(u32 x, u32 y, u32 z)`: the thread group counts of a mesh
/// dispatch. Its logged call sites jump to it through the list's table with
/// the counts in edx, r8d and r9d, y and z each 1.
const DISPATCH_MESH: usize = 129;
/// The console's frame pacing, read from run 26's call sites:
/// `(output, interval in microseconds, period in intervals, flags)` (the
/// title passes 33 333 us, a 30 Hz interval, with period 3 or 2), then
/// `(event kind, offset in microseconds, allowed periods, flags)`. The title
/// breaks when the second fails.
const SET_FRAME_INTERVAL: usize = 78;
/// `GetDescriptorHandleIncrementSize(type)`, as on the PC; run 27's call
/// sites ask for types 0 to 4 and size the title's descriptor heaps by it.
const GET_DESCRIPTOR_HANDLE_INCREMENT_SIZE: usize = 15;
const SCHEDULE_FRAME_EVENT: usize = 79;
/// The console's second queue creation, with the queue interface.
// shortcut: taken as a queue creation from its arguments in run 22; check
// its description when the translator serves queues.
const CREATE_COMMAND_QUEUE_X: usize = 48;

#[repr(transparent)]
struct Vtable([*const (); SLOTS]);
// SAFETY: immutable, and it names only functions.
unsafe impl Sync for Vtable {}

/// A graphics object: its vtable, then room for the fields the title's
/// inline methods touch. A list's fields stay zero on purpose: the title
/// then finds no room in the list's own buffer and makes every command a
/// method call (run 63; docs/shader-draw-form.md §9.1).
#[repr(C)]
struct Object {
    vtable: &'static Vtable,
    _fields: [AtomicU64; OBJECT_BYTES / 8 - 1],
}

/// Bytes of an object. The title writes a command list's fields up to
/// +0x564 itself (run 42: a bound pipeline's 32 bytes at +0x544).
// shortcut: one page for every kind, as no console object's size is known;
// size each kind from the console's layout when the translator serves its
// fields (step 3).
const OBJECT_BYTES: usize = 0x1000;

impl Object {
    const fn new(vtable: &'static Vtable) -> Object {
        Object {
            vtable,
            _fields: [const { AtomicU64::new(0) }; OBJECT_BYTES / 8 - 1],
        }
    }
}

/// The one device.
// shortcut: one device for the process, its fields never read by the
// host; give each device its own state when the translator serves one.
static DEVICE: Object = Object::new(&VTABLES[DEVICE_KIND]);

/// A call on method `n` of the `kind` object `this` with its argument
/// words: counted, answered `E_NOTIMPL`. The first calls of each method
/// and every call of the named frames are printed with each word
/// described; a list's own fields follow at its first calls and at each
/// draw-shaped call of those frames.
fn unserved(kind: usize, n: usize, this: usize, args: [usize; trace::ARGS]) -> u32 {
    not_served(kind, n, this, args, trace::seen(kind, n))
}

/// As `unserved`, for a call already counted as `seen`.
fn not_served(
    kind: usize,
    n: usize,
    this: usize,
    args: [usize; trace::ARGS],
    seen: trace::Seen,
) -> u32 {
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    if kind == DEVICE_KIND && matches!(n, CREATE_CONSTANT_BUFFER_VIEW | COPY_DESCRIPTORS_SIMPLE) {
        // Copied out first, so the two locks are never held together.
        let heaps = HEAPS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        view::note_unserved_fills(n, &args, &heaps, &mut write_targets());
    }
    if kind == LIST_KIND && is_kind(this as *const c_void, LIST_KIND) {
        if list::unmarked(n) {
            with_run(|r| r.hatches.add(Hatch::ListCallUnmarked));
        } else if !QUERY_SLOTS.contains(&n)
            && !list::records_its_unset(this as *const list::List, n)
        {
            list::mark(this as *const list::List, n);
        }
    }
    // Asked again only here: a refused call, never a served one.
    let refused = (kind == DEVICE_KIND)
        .then(|| {
            let replays = with_run(view::replays) == Some(true);
            let refuse_unchecked = view::early_views_refused();
            view::RefusedView::of(n, replays, refuse_unchecked, this as *const Object, args)
        })
        .flatten();
    if trace::unserved_logged(kind, n, &args, &seen, refused) {
        let frame = seen.frame;
        let words = trace::words(&args);
        let line = trace::call_line(frame, KINDS[kind], n, this, &trace::thread(), &words);
        eprintln!("[graphics] {line} not served, callers {}", callers());
        if kind == DEVICE_KIND {
            let line = view::unserved_view_line(
                n,
                &args,
                |id| view::host_resource(id).map(|r| (r.address, r.width())),
                heap_slot,
                crate::shaders::title_bytes,
                refused.as_ref().map(|r| r as &dyn std::fmt::Display),
            );
            if let Some(line) = line {
                eprintln!("[graphics] frame {frame}: {line}");
            }
        }
        if kind == LIST_KIND && n == BARRIER {
            for line in trace::barrier_lines(args[0] as u32, args[1] as u64, trace::read) {
                eprintln!("[graphics] frame {frame}: list {this:#x} method {n} {line}");
            }
        }
        if kind == LIST_KIND {
            for line in list::evidence(n, &args) {
                eprintln!("[graphics] frame {frame}: list {this:#x} method {n} {line}");
            }
        }
        if kind == LIST_KIND && is_kind(this as *const c_void, LIST_KIND) && seen.with_fields(n) {
            // SAFETY: a list this module made, alive for the process.
            let fields = set_fields(&fields_of(unsafe { &*(this as *const Object) }));
            eprintln!("[graphics] frame {frame}: list {this:#x} fields set: {fields}");
        }
    }
    E_NOTIMPL
}

/// Whether `p` is an object of `kind` made here, told by its vtable.
fn is_kind(p: *const c_void, kind: usize) -> bool {
    // SAFETY: a non-null pointer the title passed as an object or a
    // buffer; both are at least a pointer long.
    !p.is_null() && std::ptr::eq(unsafe { *p.cast::<*const Vtable>() }, &VTABLES[kind])
}

/// The return addresses above this call, as offsets into the title image
/// where they fall in it, so a run names the call sites to disassemble.
#[cfg(windows)]
fn callers() -> String {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let base = with_run(|r| r.base).unwrap_or(0);
    let mut frames = [std::ptr::null_mut(); 6];
    // SAFETY: fills at most `frames.len()` entries of a local array.
    let n = unsafe {
        RtlCaptureStackBackTrace(
            1,
            frames.len() as u32,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let named: Vec<String> = frames[..usize::from(n)]
        .iter()
        .map(|&f| match (f as u64).checked_sub(base) {
            Some(rva) if base != 0 && rva < 1 << 32 => format!("title+{rva:#x}"),
            _ => format!("{:#x}", f as u64),
        })
        .collect();
    named.join(" ")
}

#[cfg(not(windows))]
fn callers() -> &'static str {
    "(not walked off Windows)"
}

/// Any method not served. After `this` come the three argument registers
/// and five stack words. The stack words lie above the shadow space in the
/// caller's frame, which the caller owns, so reading them is safe whatever
/// the title passed.
#[allow(clippy::too_many_arguments)]
extern "win64" fn method<const K: usize, const N: usize>(
    this: *const Object,
    a: usize,
    b: usize,
    c: usize,
    s0: usize,
    s1: usize,
    s2: usize,
    s3: usize,
    s4: usize,
) -> u32 {
    unserved(K, N, this as usize, [a, b, c, s0, s1, s2, s3, s4])
}

/// `AddRef`/`Release` on an object that lives as long as the process.
extern "win64" fn one_reference(_this: *const Object) -> u32 {
    1
}

/// Reads `N` bytes the title points at, when not null.
fn bytes<const N: usize>(at: *const [u8; N]) -> Option<[u8; N]> {
    // SAFETY: the title's structure, when not null.
    unsafe { at.as_ref() }.copied()
}

/// A new `kind` object for interface `iid`, given through `out` and named
/// on stderr with `detail`.
// shortcut: these objects only name their methods, and live as long as the
// process; the translator gives each a host object (step 3).
fn made(kind: usize, iid: *const [u8; 16], detail: String, out: *mut *const c_void) -> u32 {
    made_as(kind, iid, detail, out, |object| object)
}

/// As [`made`], for a typed object: `typed` puts the new object first in
/// a `#[repr(C)]` type, its host fields after.
fn made_as<T: 'static>(
    kind: usize,
    iid: *const [u8; 16],
    detail: String,
    out: *mut *const c_void,
    typed: impl FnOnce(Object) -> T,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    let object: &'static T = kept(kind, typed(Object::new(&VTABLES[kind])));
    eprintln!(
        "[graphics] {} {:p} made for interface {:02x?}, {detail}",
        KINDS[kind],
        object,
        bytes(iid)
    );
    // SAFETY: the title's out-pointer, not null.
    unsafe { *out = (object as *const T).cast() };
    S_OK
}

/// Objects made for the title and kept for the run, by kind ([`KINDS`]):
/// how many, and their bytes. Process counters, as the title's create
/// calls carry no host state (coding rule 16); added at each create, so
/// the `[measure] memory` line walks nothing (§12.4 step 66).
static KEPT_OBJECTS: [AtomicU64; KINDS.len()] = [const { AtomicU64::new(0) }; KINDS.len()];
static KEPT_BYTES: [AtomicU64; KINDS.len()] = [const { AtomicU64::new(0) }; KINDS.len()];

/// Counts a `kind` object of `bytes` kept for the run.
fn count_kept(kind: usize, bytes: usize) {
    KEPT_OBJECTS[kind].fetch_add(1, Ordering::Relaxed);
    KEPT_BYTES[kind].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// `object`, a `kind` object, kept for the run and counted.
// shortcut: every object but a committed resource lives as long as the
// process (one page each, `OBJECT_BYTES`); give them a reference count as
// resources have when the count shows them grow in a run.
fn kept<T>(kind: usize, object: T) -> &'static T {
    count_kept(kind, std::mem::size_of::<T>());
    Box::leak(Box::new(object))
}

/// Each kind of object kept for the run so far with how many and their
/// bytes, for the `[measure] memory` line; kinds with none left out. A
/// resource here is one over title memory, kept past its last release
/// (`Hatch::ResourceKeptPastRelease`); committed ones are freed.
pub fn objects_kept() -> Vec<(&'static str, u64, u64)> {
    (0..KINDS.len())
        .map(|kind| {
            let count = KEPT_OBJECTS[kind].load(Ordering::Relaxed);
            (KINDS[kind], count, KEPT_BYTES[kind].load(Ordering::Relaxed))
        })
        .filter(|&(_, count, _)| count != 0)
        .collect()
}

/// A resource at a fixed address: the object, then what its methods
/// answer.
#[repr(C)]
struct Resource {
    object: Object,
    address: u64,
    desc: [u8; RESOURCE_DESC_BYTES],
    /// Made over title memory (`CreateResourceAtAddress`), not host memory.
    title: bool,
    /// A buffer barrier gave it unordered access, a list copy from such a
    /// buffer landed in it or a query resolve names it: the title's GPU may
    /// write it
    /// (docs/shader-draw-form.md §12.4 step 6). The [`WrittenBy`] bits of
    /// each way it was marked. Only ever set: the object is leaked and
    /// shared by the title's threads.
    gpu_written: AtomicU8,
    /// An indirect mesh dispatch took its arguments from it, and it was
    /// noted in [`WRITE_TARGETS`] then. Only ever set.
    mesh_arguments: AtomicBool,
    /// The title's references to it: 1 when made. Changed only under the
    /// [`RESOURCES`] lock: a release under its write lock, an `AddRef`
    /// under its read lock.
    references: AtomicU32,
    /// Its last reference was released and it stays registered, as a
    /// resource over title memory does: `Hatch::ResourceKeptPastRelease`
    /// was counted for it.
    kept: AtomicBool,
    /// The title has mapped it (step 67.1). Only ever set.
    mapped: AtomicBool,
    /// A committed resource's host memory at `address`, freed with the
    /// record; `None` over title memory.
    memory: Option<std::alloc::Layout>,
}

impl Drop for Resource {
    fn drop(&mut self) {
        if let Some(layout) = self.memory {
            // SAFETY: allocated in `committed` with this layout, and owned
            // by this record alone: the title's last release took it out
            // of `RESOURCES`, and the last host handle is going.
            unsafe { std::alloc::dealloc(self.address as *mut u8, layout) };
            let bytes = layout.size() as u64;
            RESOURCE_BYTES_WAITING.fetch_sub(bytes, Ordering::Relaxed);
            RESOURCE_BYTES_FREED.fetch_add(bytes, Ordering::Relaxed);
        }
    }
}

/// Every resource the title holds, by the address of its object: what a
/// title word is looked up in before the host reads it as a resource, so
/// a word that names no live resource is never dereferenced. A global, as
/// the title's calls carry no host state (coding rule 16).
static RESOURCES: RwLock<BTreeMap<u64, Arc<Resource>>> = RwLock::new(BTreeMap::new());

/// [`RESOURCES`] to read, also after a panic poisoned it.
fn resources() -> RwLockReadGuard<'static, BTreeMap<u64, Arc<Resource>>> {
    RESOURCES.read().unwrap_or_else(PoisonError::into_inner)
}

impl Resource {
    /// A resource over `address`, of `desc`, over title memory when `title`;
    /// owning the host memory there of layout `memory` when it is given.
    fn new(
        address: u64,
        desc: [u8; RESOURCE_DESC_BYTES],
        title: bool,
        memory: Option<std::alloc::Layout>,
    ) -> Resource {
        Resource {
            object: Object::new(&VTABLES[RESOURCE_KIND]),
            address,
            desc,
            title,
            gpu_written: AtomicU8::new(0),
            mesh_arguments: AtomicBool::new(false),
            references: AtomicU32::new(1),
            kept: AtomicBool::new(false),
            mapped: AtomicBool::new(false),
            memory,
        }
    }

    /// Its title address, or 0 when it is not over title memory: only one
    /// that is has an address a T# names.
    fn title_address(&self) -> u64 {
        if self.title {
            self.address
        } else {
            0
        }
    }

    /// Keeps `resource` in [`RESOURCES`] and gives the title's pointer to it.
    fn register(resource: Resource) -> *const Resource {
        let resource = Arc::new(resource);
        let at = Arc::as_ptr(&resource);
        RESOURCES
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(at as u64, resource);
        at
    }
}

/// The live resource whose object is at `word`, a word the title passed;
/// `None`, without reading `word`, when it names none.
fn live_resource(word: u64) -> Option<Arc<Resource>> {
    resources().get(&word).cloned()
}

/// Calls on resources that are not live logged in a run, after which they
/// are only refused.
const STRAY_CALLS_LOGGED: u32 = 8;
/// Such calls logged so far.
static STRAY_CALLS: AtomicU32 = AtomicU32::new(0);

/// Logs, under its cap, that the title called `what` on `this`, which
/// names no live resource.
fn stray_call(what: &str, this: *const Object) {
    if trace::take(&STRAY_CALLS, STRAY_CALLS_LOGGED) {
        eprintln!(
            "[graphics] frame {}: {what} on {this:p}, which is no live resource: refused",
            trace::frame()
        );
    }
}

/// A resource's `AddRef()`: its new count; 0 for no live resource.
extern "win64" fn resource_add_ref(this: *const Object) -> u32 {
    let live = resources();
    match live.get(&(this as u64)) {
        Some(resource) => resource.references.fetch_add(1, Ordering::Relaxed) + 1,
        None => {
            drop(live);
            stray_call("AddRef", this);
            0
        }
    }
}

/// A resource's `Release()`: its new count. At the last release a
/// committed resource leaves [`RESOURCES`] and its record and memory go
/// to the run's GPU to free once its work cannot use them
/// ([`GpuMemory::resource_released`]); one over title memory stays
/// registered, counted `Hatch::ResourceKeptPastRelease`.
extern "win64" fn resource_release(this: *const Object) -> u32 {
    with_run(|run| release_in(Some(run), this)).unwrap_or_else(|| release_in(None, this))
}

/// [`resource_release`] in `run`, if any: with no run, or a run with no
/// GPU, a committed resource's memory goes at once.
fn release_in(run: Option<&RunContext>, this: *const Object) -> u32 {
    match release(this as u64) {
        Releasing::Left(count) => count,
        Releasing::Kept { first } => {
            if first {
                if let Some(run) = run {
                    run.hatches.add(Hatch::ResourceKeptPastRelease);
                }
            }
            0
        }
        Releasing::Last(released) => {
            match run.and_then(RunContext::gpu) {
                Some(gpu) => gpu.resource_released(released),
                None => drop(released),
            }
            0
        }
        Releasing::Stray => {
            stray_call("Release", this);
            0
        }
    }
}

/// What a release did ([`release`]).
enum Releasing {
    /// References are left: this many.
    Left(u32),
    /// The last went, and the resource stays registered; `first` the
    /// first time its count reached 0.
    Kept { first: bool },
    /// The last went: the resource is out of [`RESOURCES`].
    Last(anaconda_memory::Released),
    /// It named no live resource, or one with no reference left.
    Stray,
}

/// Takes one of the title's references to the resource at `word`. The
/// write lock makes the last release and a lookup exclusive, so no thread
/// finds a resource after its last release, and the count cannot go
/// below 0.
fn release(word: u64) -> Releasing {
    let mut live = RESOURCES.write().unwrap_or_else(PoisonError::into_inner);
    let Some(resource) = live.get(&word) else {
        return Releasing::Stray;
    };
    let count = resource.references.load(Ordering::Relaxed);
    if count == 0 {
        return Releasing::Stray;
    }
    resource.references.store(count - 1, Ordering::Relaxed);
    if count > 1 {
        return Releasing::Left(count - 1);
    }
    if resource.title {
        let first = !resource.kept.swap(true, Ordering::Relaxed);
        return Releasing::Kept { first };
    }
    let resource = live.remove(&word).expect("looked up under the same lock");
    drop(live);
    // Its address can be reused once it is freed: a buffer made there then
    // must not read as the GPU-written or mesh arguments one it was.
    if resource.gpu_written() || resource.mesh_arguments.load(Ordering::Relaxed) {
        write_targets().released(resource.address, resource.width());
    }
    let bytes = resource.memory.map_or(0, |memory| memory.size() as u64);
    RESOURCE_BYTES_LIVE.fetch_sub(bytes, Ordering::Relaxed);
    RESOURCE_BYTES_WAITING.fetch_add(bytes, Ordering::Relaxed);
    Releasing::Last(anaconda_memory::Released {
        resource: word,
        address: resource.address,
        bytes,
        keep: Box::new(resource),
    })
}

/// The host memory of committed resources so far in a run, for the
/// `[measure] memory` line (docs/shader-draw-form.md §12.4 step 66).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceCounts {
    /// Bytes of every committed resource made in the run.
    pub made: u64,
    /// Bytes of the committed resources the title still holds.
    pub live: u64,
    /// Bytes of the committed resources the title released for the last
    /// time and the host has not freed yet: the GPU's work may still use
    /// them.
    pub waiting: u64,
    /// Bytes of committed resources freed.
    pub freed: u64,
}

/// The [`ResourceCounts`] figures. Process counters, as [`UNMET_WAITS`]
/// and [`MARKS`] are: the title's create and release calls carry no host
/// state (coding rule 16).
static RESOURCE_BYTES_MADE: AtomicU64 = AtomicU64::new(0);
static RESOURCE_BYTES_LIVE: AtomicU64 = AtomicU64::new(0);
static RESOURCE_BYTES_WAITING: AtomicU64 = AtomicU64::new(0);
static RESOURCE_BYTES_FREED: AtomicU64 = AtomicU64::new(0);

/// What committed resources hold now, read with no lock.
pub fn resource_counts() -> ResourceCounts {
    ResourceCounts {
        made: RESOURCE_BYTES_MADE.load(Ordering::Relaxed),
        live: RESOURCE_BYTES_LIVE.load(Ordering::Relaxed),
        waiting: RESOURCE_BYTES_WAITING.load(Ordering::Relaxed),
        freed: RESOURCE_BYTES_FREED.load(Ordering::Relaxed),
    }
}

/// Why a buffer is taken as one the title's GPU may write: a bit each in
/// [`Resource::gpu_written`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum WrittenBy {
    /// A buffer barrier record gave it unordered access.
    Barrier = 1,
    /// A list copy from a buffer the title's GPU may write landed in it, or
    /// a query resolve (list slot 30) names it: the CPU writes it out of
    /// order with replay.
    Copy = 2,
}

/// The buffers the compute root tables' log checks a descriptor against:
/// every buffer marked GPU-written, and every indirect mesh arguments
/// buffer read, this run (docs/shader-draw-form.md §12.4 step 7).
static WRITE_TARGETS: Mutex<WriteTargets> = Mutex::new(WriteTargets::new());

/// What [`WRITE_TARGETS`] holds, for the run's measure line; `None`,
/// without waiting, while a thread holds it: the report at the time limit
/// must end a run that is stuck ([`anaconda_memory::if_free`]).
pub fn write_target_counts() -> Option<TargetCounts> {
    anaconda_memory::if_free(&WRITE_TARGETS, WriteTargets::counts)
}

/// [`WRITE_TARGETS`], locked.
pub(crate) fn write_targets() -> std::sync::MutexGuard<'static, WriteTargets> {
    WRITE_TARGETS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Buffers logged when first marked one way or the other, from the start
/// of a run: which of the GPU-written buffers a barrier marks and which a
/// copy (docs/shader-draw-form.md §12.4 step 7).
const MARKS_LOGGED: u32 = 64;
/// Marks logged so far, up to [`MARKS_LOGGED`].
static MARKS: AtomicU32 = AtomicU32::new(0);

impl Resource {
    /// Notes that the title's GPU may write it, for the rest of the run,
    /// and why; the first time for each reason, logs it under its cap.
    fn mark_gpu_written(&self, by: WrittenBy) {
        let before = self.gpu_written.fetch_or(by as u8, Ordering::Relaxed);
        if before == 0 {
            write_targets().add_gpu_written(self.address, self.width());
        }
        if before & by as u8 == 0 && trace::take(&MARKS, MARKS_LOGGED) {
            eprintln!(
                "[graphics] frame {}: buffer at {:#x} marked GPU-written by {by:?}",
                trace::frame(),
                self.address
            );
        }
    }

    /// Notes it in [`WRITE_TARGETS`] as an indirect mesh arguments buffer,
    /// the first time only: its address and width never change, so a
    /// later note would change nothing but take the lock.
    fn note_mesh_arguments(&self) {
        if !self.mesh_arguments.swap(true, Ordering::Relaxed) {
            write_targets().add_mesh_arguments(self.address, self.width());
        }
    }

    /// The bytes a null `Map` or `Unmap` range names: a committed
    /// resource's footprint, a buffer's width, else none known (0).
    fn mapped_bytes(&self) -> u64 {
        self.memory
            .map_or_else(|| self.width(), |memory| memory.size() as u64)
    }

    /// Its D3D12 dimension, as its description gives it (1 a buffer to 4
    /// a 3D texture).
    fn dimension(&self) -> u32 {
        u32::from_le_bytes([self.desc[0], self.desc[1], self.desc[2], self.desc[3]])
    }

    /// Its width in bytes, 0 when it is not a buffer.
    fn width(&self) -> u64 {
        let buffer = anaconda_memory::list::copy::Buffer {
            address: self.address,
            desc: &self.desc,
        };
        buffer.width().unwrap_or(0)
    }

    /// Whether the title's GPU may write it.
    fn gpu_written(&self) -> bool {
        self.gpu_written.load(Ordering::Relaxed) != 0
    }

    /// What marked it GPU-written, as replay's freshness rule takes it
    /// (compute replay plan C6): a copy's mark wins, since the queue makes
    /// copies on the CPU out of order with replay.
    fn writer(&self) -> Writer {
        let bits = self.gpu_written.load(Ordering::Relaxed);
        if bits & WrittenBy::Copy as u8 != 0 {
            Writer::Copy
        } else if bits & WrittenBy::Barrier as u8 != 0 {
            Writer::Barrier
        } else {
            Writer::Cpu
        }
    }

    /// The ways it was marked GPU-written, as a log names them: `none`,
    /// `Barrier`, `Copy` or both.
    fn written_by(&self) -> String {
        let bits = self.gpu_written.load(Ordering::Relaxed);
        let ways: Vec<_> = [WrittenBy::Barrier, WrittenBy::Copy]
            .into_iter()
            .filter(|&by| bits & by as u8 != 0)
            .map(|by| format!("{by:?}"))
            .collect();
        if ways.is_empty() {
            "none".to_string()
        } else {
            ways.join(" and ")
        }
    }
}

/// The console's `CreateResourceAtAddress(address, desc, state, clear,
/// riid, out)`: a resource over memory the title already holds; on the
/// console's one memory its GPU address is its CPU address.
// shortcut: the resource only answers its address; the translator places a
// host resource over the memory (step 2).
extern "win64" fn create_resource_at_address(
    _this: *const Object,
    address: u64,
    desc: *const [u8; RESOURCE_DESC_BYTES],
    state: u32,
    _clear: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    eprintln!(
        "[graphics] resource made at {address:#x} for interface {:02x?}, state {state:#x}, \
         description {:02x?}",
        bytes(iid),
        bytes(desc)
    );
    let desc = bytes(desc).unwrap_or([0; RESOURCE_DESC_BYTES]);
    let resource = Resource::register(Resource::new(address, desc, true, None));
    // Kept for the run, even past its last release.
    count_kept(RESOURCE_KIND, std::mem::size_of::<Resource>());
    // SAFETY: the title's out-pointer, not null.
    unsafe { *out = resource.cast() };
    S_OK
}

/// The size and alignment of `desc`, counting a format the table does not
/// know.
fn sized(desc: &[u8; RESOURCE_DESC_BYTES]) -> (u64, u64) {
    let (size, alignment, known) = crate::footprint::footprint(desc);
    if !known {
        with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    }
    (size, alignment)
}

/// `GetResourceAllocationInfo(visibleMask, count, descs)`, buffer first:
/// `{size, alignment}`, the descriptions laid end to end, each at its own
/// alignment.
extern "win64" fn get_resource_allocation_info(
    ret: *mut [u64; 2],
    this: *const Object,
    visible: u32,
    count: u32,
    descs: *const [u8; RESOURCE_DESC_BYTES],
) -> *mut [u64; 2] {
    get_resource_allocation_info1(ret, this, visible, count, descs, std::ptr::null_mut())
}

/// `GetResourceAllocationInfo1(visibleMask, count, descs, info)`, buffer
/// first (run 39): as `GetResourceAllocationInfo`, and each description's
/// `{offset, alignment, size}` written to `info` when it is not null.
extern "win64" fn get_resource_allocation_info1(
    ret: *mut [u64; 2],
    _this: *const Object,
    _visible: u32,
    count: u32,
    descs: *const [u8; RESOURCE_DESC_BYTES],
    info: *mut [u64; 3],
) -> *mut [u64; 2] {
    let (mut size, mut alignment) = (0u64, 0u64);
    for i in 0..count as usize {
        // SAFETY: the title's `count` descriptions.
        let (s, a) = sized(unsafe { &*descs.add(i) });
        let offset = size.next_multiple_of(a);
        if !info.is_null() {
            // SAFETY: the title's array of `count` entries, when not null.
            unsafe { *info.add(i) = [offset, a, s] };
        }
        (size, alignment) = (offset + s, alignment.max(a));
    }
    // SAFETY: the title's return buffer.
    unsafe { *ret = [size, alignment] };
    ret
}

/// The console's committed resource creation: a resource over new zeroed
/// memory of the description's size, its GPU address its CPU address. The
/// memory is freed after the title's last release (§12.4 step 66).
// shortcut: the heap properties, flags, layout and clear value are only
// logged; the translator makes a host resource (step 3), and where it
// lives on the GPU is step 67 (design §2.1).
#[allow(clippy::too_many_arguments)]
extern "win64" fn create_committed_resource(
    _this: *const Object,
    _heap: *const c_void,
    flags: u32,
    desc: *const [u8; RESOURCE_DESC_BYTES],
    layout: u32,
    _clear: *const c_void,
    _session: *const c_void,
    _castable_count: u32,
    _castable: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    committed(flags, desc, layout, iid, out)
}

/// The PC's `CreateCommittedResource(heap, flags, desc, state, clear,
/// riid, out)`: as the console's.
extern "win64" fn create_committed_resource_pc(
    _this: *const Object,
    _heap: *const c_void,
    flags: u32,
    desc: *const [u8; RESOURCE_DESC_BYTES],
    state: u32,
    _clear: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    committed(flags, desc, state, iid, out)
}

/// A committed resource of `desc`, its initial layout or state `layout`.
fn committed(
    flags: u32,
    desc: *const [u8; RESOURCE_DESC_BYTES],
    layout: u32,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title's description, when not null.
    let Some(d) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let (size, alignment) = sized(d);
    let Ok(memory) = std::alloc::Layout::from_size_align(size as usize, alignment as usize) else {
        return E_OUTOFMEMORY;
    };
    // SAFETY: a non-zero size; the record frees it after the title's last
    // release (`Drop for Resource`).
    let address = unsafe { std::alloc::alloc_zeroed(memory) } as u64;
    if address == 0 {
        return E_OUTOFMEMORY;
    }
    RESOURCE_BYTES_MADE.fetch_add(size, Ordering::Relaxed);
    RESOURCE_BYTES_LIVE.fetch_add(size, Ordering::Relaxed);
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    eprintln!(
        "[graphics] committed resource made at {address:#x} ({size:#x} bytes) for interface \
         {:02x?}, heap flags {flags:#x}, layout or state {layout:#x}, description {:02x?}",
        bytes(iid),
        bytes(desc)
    );
    let resource = Resource::register(Resource::new(address, *d, false, Some(memory)));
    // SAFETY: the title's out-pointer, not null.
    unsafe { *out = resource.cast() };
    S_OK
}

/// The bytes a `Map` read range or `Unmap` written range names, as
/// (offset, length) in a resource of `whole` bytes: all of it for a null
/// range, none (`None`) for an empty one, as D3D12 reads them. The title's
/// range is cut to the resource, and names nothing past its end; for a
/// size not known (`whole` 0) it names only the byte at its start.
fn range_named(range: *const c_void, whole: u64) -> Option<(u64, u64)> {
    // SAFETY: the title's range, two pointer-sized offsets, when not null.
    match unsafe { range.cast::<[u64; 2]>().as_ref() } {
        None => Some((0, whole)),
        Some(&[begin, end]) if whole == 0 => (end > begin).then_some((begin, 0)),
        Some(&[begin, end]) => {
            let end = end.min(whole);
            (end > begin).then(|| (begin, end - begin))
        }
    }
}

/// A resource's `Map(subresource, range, data)`: its own address;
/// `E_INVALIDARG` for no live resource. The first map of a committed
/// resource, and a read range over a section the GPU wrote, are counted
/// for the `[measure] sections` line (step 67.1).
extern "win64" fn map(this: *const Object, _sub: u32, range: *const c_void, data: *mut u64) -> u32 {
    let Some(resource) = live_resource(this as u64) else {
        stray_call("Map", this);
        return E_INVALIDARG;
    };
    let sections = run_sections();
    if resource.memory.is_some() && !resource.mapped.swap(true, Ordering::Relaxed) {
        sections.first_map(resource.dimension());
    }
    if let Some((offset, bytes)) = range_named(range, resource.mapped_bytes()) {
        sections.cpu_read(resource.address.saturating_add(offset), bytes);
    }
    // SAFETY: the title's out-pointer, when not null.
    if let Some(data) = unsafe { data.as_mut() } {
        *data = resource.address;
    }
    S_OK
}

/// A resource's `Unmap(subresource, range)`: nothing to write back. The
/// bytes its written range names are the CPU writes the host sees, counted
/// for the `[measure] sections` line (step 67.1).
extern "win64" fn unmap(this: *const Object, _sub: u32, range: *const c_void) {
    if let Some(resource) = live_resource(this as u64) {
        if let Some((offset, bytes)) = range_named(range, resource.mapped_bytes()) {
            let at = resource.address.saturating_add(offset);
            run_sections().access(at, bytes, Access::CpuWrite);
        }
    }
}

/// A resource's `GetDesc()`, buffer after `this`: its description; the
/// buffer left as it is for no live resource.
extern "win64" fn get_resource_desc(
    this: *const Object,
    out: *mut [u8; RESOURCE_DESC_BYTES],
) -> *mut [u8; RESOURCE_DESC_BYTES] {
    let Some(resource) = live_resource(this as u64) else {
        stray_call("GetDesc", this);
        return out;
    };
    // SAFETY: the title's buffer, when not null.
    if let Some(out) = unsafe { out.as_mut() } {
        *out = resource.desc;
    }
    out
}

/// A resource's `GetGPUVirtualAddress()`: its address; 0 for no live
/// resource.
extern "win64" fn get_gpu_virtual_address(this: *const Object) -> u64 {
    match live_resource(this as u64) {
        Some(resource) => resource.address,
        None => {
            stray_call("GetGPUVirtualAddress", this);
            0
        }
    }
}

/// A descriptor heap: the object, its description (type, count, flags,
/// node mask) and the memory its descriptors live in.
#[repr(C)]
struct Heap {
    object: Object,
    desc: [u32; 4],
    start: u64,
}

/// The console's heap description (run 33): the PC's type, count, flags
/// and node mask, then the memory the title gives the heap and its size,
/// both zero when it gives none. Some calls pass only the PC's 16 bytes
/// (run 35), so the memory is taken only when its size is the heap's.
#[repr(C)]
#[derive(Clone, Copy)]
struct HeapDesc {
    desc: [u32; 4],
    address: u64,
    bytes: u64,
}

/// `CreateDescriptorHeap(desc, riid, out)`: a heap whose descriptors live
/// in the title's memory when it gives some (the title checks the start
/// is that address), else in zeroed host memory. Its CPU and GPU start are
/// the same address, as on the console's one memory.
// shortcut: host memory made here is never freed, and the GPU does not
// read a heap yet; the translator gives each heap a host heap (step 3).
extern "win64" fn create_descriptor_heap(
    _this: *const Object,
    desc: *const HeapDesc,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title's description, when not null.
    let Some(desc) = (unsafe { desc.as_ref() }).copied() else {
        return E_POINTER;
    };
    let [heap_type, count, flags, _] = desc.desc;
    let given =
        desc.address != 0 && desc.bytes == u64::from(count) * u64::from(increment(heap_type));
    let start = if given {
        desc.address
    } else {
        let size = count as usize * increment(heap_type) as usize;
        Vec::leak(vec![0u64; size.div_ceil(8).max(1)]).as_ptr() as u64
    };
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    eprintln!(
        "[graphics] descriptor heap made for interface {:02x?}: type {heap_type}, \
         {count} descriptors, flags {flags:#x}, title memory {:#x} ({:#x} bytes)",
        bytes(iid),
        desc.address,
        desc.bytes
    );
    remember_heap(
        &mut HEAPS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        view::HeapSpan {
            start,
            count,
            increment: descriptor_bytes(heap_type),
        },
    );
    let heap: &'static Heap = kept(
        HEAP_KIND,
        Heap {
            object: Object::new(&VTABLES[HEAP_KIND]),
            desc: desc.desc,
            start,
        },
    );
    // SAFETY: the title's out-pointer, not null.
    unsafe { *out = (heap as *const Heap).cast() };
    S_OK
}

/// Each descriptor heap made: its start, descriptor count and bytes a
/// descriptor, so a logged descriptor handle can be named by its heap and
/// index (compute replay plan E).
// shortcut: a list for the process, scanned, capped at HEAPS_KEPT; enough
// for the evidence logs, replace by the heap objects once views are served
// (compute replay plan D).
static HEAPS: Mutex<Vec<view::HeapSpan>> = Mutex::new(Vec::new());

/// The most heaps [`HEAPS`] keeps; past it the oldest is dropped.
const HEAPS_KEPT: usize = 256;

/// Keeps `span` in `heaps`: a heap made again at the same start (title
/// memory reused) replaces the old one, and past [`HEAPS_KEPT`] the oldest
/// goes.
fn remember_heap(heaps: &mut Vec<view::HeapSpan>, span: view::HeapSpan) {
    heaps.retain(|heap| heap.start != span.start);
    if heaps.len() >= HEAPS_KEPT {
        heaps.remove(0);
    }
    heaps.push(span);
}

/// The heap start and descriptor index of `handle` in a heap made here.
fn heap_slot(handle: u64) -> Option<(u64, u64)> {
    let heaps = HEAPS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    view::slot_in(&heaps, handle)
}

/// A heap method that returns a structure: the heap and the return
/// buffer, in whichever order the caller passed them. The console's
/// convention puts the buffer first (as `GetCustomHeapProperties` shows),
/// the PC's puts `this` first; a heap is told by its vtable.
fn heap_and_buffer<T>(a: *mut c_void, b: *mut c_void) -> Option<(&'static Heap, *mut T)> {
    let is_heap = |p: *mut c_void| is_kind(p, HEAP_KIND);
    let (heap, buffer) = if is_heap(a) { (a, b) } else { (b, a) };
    if !is_heap(heap) || buffer.is_null() {
        return None;
    }
    // SAFETY: a heap made here.
    Some((unsafe { &*heap.cast::<Heap>() }, buffer.cast()))
}

/// `GetDesc()`: the heap's description.
extern "win64" fn heap_desc(a: *mut c_void, b: *mut c_void) -> *mut c_void {
    if let Some((heap, out)) = heap_and_buffer::<[u32; 4]>(a, b) {
        // SAFETY: the title's return buffer.
        unsafe { *out = heap.desc };
        return out.cast();
    }
    std::ptr::null_mut()
}

/// `GetCPUDescriptorHandleForHeapStart()` and the GPU one: the heap's
/// memory. The console returns the 8-byte handle in rax with the heap
/// alone in rcx (run 33: rdx holds a stale lock word), so nothing is
/// written through rdx.
extern "win64" fn heap_start(this: *const Heap) -> u64 {
    // SAFETY: only a heap's vtable has this method.
    unsafe { (*this).start }
}

/// `CreateCommandQueue(desc, riid, out)`, at slot `SLOT`.
extern "win64" fn create_command_queue<const SLOT: usize>(
    _this: *const Object,
    desc: *const [u8; QUEUE_DESC_BYTES],
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    let detail = format!("by slot {SLOT}, description {:02x?}", bytes(desc));
    made(QUEUE_KIND, iid, detail, out)
}

/// `CreateCommandAllocator(type, riid, out)`.
extern "win64" fn create_command_allocator(
    _this: *const Object,
    list_type: u32,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    made(ALLOCATOR_KIND, iid, format!("type {list_type}"), out)
}

/// A fence: the object, then its completed value.
#[repr(C)]
struct Fence {
    object: Object,
    value: AtomicU64,
}

/// `CreateFence(initial, flags, riid, out)`.
extern "win64" fn create_fence(
    _this: *const Object,
    initial: u64,
    flags: u32,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    eprintln!(
        "[graphics] fence made for interface {:02x?}, initial {initial:#x}, flags {flags:#x}",
        bytes(iid)
    );
    let fence: &'static Fence = kept(
        FENCE_KIND,
        Fence {
            object: Object::new(&VTABLES[FENCE_KIND]),
            value: AtomicU64::new(initial),
        },
    );
    // SAFETY: the title's out-pointer, not null.
    unsafe { *out = (fence as *const Fence).cast() };
    S_OK
}

/// A fence's `GetCompletedValue()`.
extern "win64" fn get_completed_value(this: *const Fence) -> u64 {
    // SAFETY: a fence made here.
    unsafe { &(*this).value }.load(Ordering::Acquire)
}

/// A fence's `Signal(value)` from the CPU.
extern "win64" fn fence_signal(this: *const Fence, value: u64) -> u32 {
    // SAFETY: a fence made here.
    unsafe { &(*this).value }.store(value, Ordering::Release);
    S_OK
}

/// The console's address of a fence's completed value, which the title
/// reads itself.
extern "win64" fn completed_value_address(this: *const Fence) -> *const AtomicU64 {
    // SAFETY: a fence made here.
    unsafe { &(*this).value }
}

/// A queue's `Signal(fence, value)`: the fence completes once the host
/// GPU has run every list executed so far, after the writes of those
/// executes (`GpuMemory::after_work`, docs/shader-draw-form.md §12.4 step
/// 23); at once when the run has no GPU or nothing is in flight.
// shortcut: after all of the host's work so far, not only the queue's own;
// complete the fence when the host queue reaches it once each title queue
// has its own (step 3).
extern "win64" fn queue_signal(this: *const Object, fence: *const Fence, value: u64) -> u32 {
    let words = [fence as usize, value as usize];
    trace::mark(QUEUE_KIND, QUEUE_SIGNAL, this as usize, &words);
    if !is_kind(fence.cast(), FENCE_KIND) {
        return E_INVALIDARG;
    }
    // A fence lives for the process (`create_fence` leaks it), so its
    // address may go to the thread that signals it.
    let at = fence as usize;
    let signal = move || {
        fence_signal(at as *const Fence, value);
    };
    // The fence is the host's, not title memory: no title bytes written.
    let held = with_run(|run| {
        run.gpu()
            .map(|gpu| gpu.after_work(Vec::new(), Box::new(signal)))
    });
    if held.flatten().is_none() {
        signal();
    }
    S_OK
}

/// A queue's `Wait(fence, value)`: nothing queued after it can start early,
/// as nothing runs. A fence short of `value` may have its signal held
/// for the GPU's work (`queue_signal`): the wait then waits for that work
/// and the writes after it ([`finish_work`]), as when each execute blocked
/// to its end, so the unmet count compares with runs before §12.4 step 23.
/// A wait still short after that is counted, as the queue must hold its
/// work for such a wait once it runs any (docs/shader-draw-form.md §9.6).
/// The first unmet waits, and each
/// one in a frame whose every call is logged, are named with the fence, the
/// waited value and the completed value, to pair with the signal lines of
/// that frame.
// shortcut: as `queue_signal`, make the host queue wait (step 3).
extern "win64" fn queue_wait(this: *const Object, fence: *const Fence, value: u64) -> u32 {
    let words = [fence as usize, value as usize];
    let seen = trace::mark(QUEUE_KIND, QUEUE_WAIT, this as usize, &words);
    if !is_kind(fence.cast(), FENCE_KIND) {
        return E_INVALIDARG;
    }
    // SAFETY: a fence made here.
    let completed = || unsafe { &(*fence).value }.load(Ordering::Acquire);
    let mut completed_now = completed();
    if unmet(completed_now, value) {
        with_run(finish_work);
        completed_now = completed();
    }
    let completed = completed_now;
    if unmet(completed, value) {
        let before = UNMET_WAITS.fetch_add(1, Ordering::Relaxed);
        if before < UNMET_LOGGED || seen.ordered {
            let (kind, thread) = (KINDS[QUEUE_KIND], trace::thread());
            let words = trace::words(&words);
            let line =
                trace::call_line(seen.frame, kind, QUEUE_WAIT, this as usize, &thread, &words);
            eprintln!("[graphics] {line}, unmet: completed value {completed:#x}");
        }
    }
    S_OK
}

/// Waits for the run's GPU work and the writes held after it
/// ([`GpuMemory::finish_work`](anaconda_memory::GpuMemory::finish_work)),
/// counting what the stops of the lists it settled say.
fn finish_work(run: &RunContext) {
    if let Some(gpu) = run.gpu() {
        list::count_stops(&run.hatches, gpu.finish_work());
    }
}

/// Whether a wait for `waited` is made before its fence, at `completed`,
/// has reached it.
fn unmet(completed: u64, waited: u64) -> bool {
    completed < waited
}

/// Unmet queue waits named on stderr outside the frames logged in order.
const UNMET_LOGGED: usize = 8;
/// Queue waits made on a fence whose completed value was below the waited
/// value.
static UNMET_WAITS: AtomicUsize = AtomicUsize::new(0);

/// The rate of the timestamps the queue writes (slot 72), in ticks a second.
pub(crate) const TIMESTAMP_FREQUENCY: u64 = 10_000_000;

/// A queue's `GetTimestampFrequency(out)`, in ticks a second.
// shortcut: no timestamp is written yet, so any nonzero rate does; give the
// host queue's rate when the translator runs queues (step 3).
extern "win64" fn get_timestamp_frequency(_this: *const Object, out: *mut u64) -> u32 {
    // SAFETY: the title's out-pointer, when not null.
    match unsafe { out.as_mut() } {
        Some(out) => {
            *out = TIMESTAMP_FREQUENCY;
            S_OK
        }
        None => E_POINTER,
    }
}

/// A pipeline: the object, then the number of its description in the
/// shader module (docs/shader-draw-form.md §9.5) and whether the host
/// carries its state, as a bind records them; none for a pipeline whose
/// stream gives no draw entries.
#[repr(C)]
struct Pipeline {
    object: Object,
    description: Option<anaconda_memory::list::Pipeline>,
    /// Made by the description form, which makes only compute pipelines.
    compute: bool,
    /// A compute pipeline's program number and form (`shaders::of_compute`),
    /// which its bind records, with what its list keeps for its program;
    /// `None` when its code was not read.
    program: Option<shaders::ComputeForm>,
    /// Set when its stream holds the console's primitive shader record (a
    /// mesh pipeline, drawn by mesh dispatches, docs/shader-draw-form.md
    /// §12) and it has no description: why not, which its bind records
    /// (§12.4 step 25). A described mesh pipeline says so in `description`.
    mesh_gap: Option<anaconda_memory::list::MeshGap>,
}

/// The console's pipeline-state creation from a description `(desc, 0, 0,
/// riid, out)`: a typed pipeline that names its methods, with no description
/// number since it is compute, and its program's number and form.
// shortcut: no host pipeline is built, counted; the console shaders need the
// translator first (step 5), then this builds one (step 4).
extern "win64" fn create_pipeline_state(
    _this: *const Object,
    desc: *const [u8; PIPELINE_DESC_BYTES],
    _a: usize,
    _b: usize,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    timed(Work::ComputeCreate, || {
        let program = bytes(desc).and_then(|desc| {
            let (line, program) = shaders::of_compute(&desc);
            eprintln!("[shader] {line}");
            program
        });
        let detail = format!("from description {:02x?}", bytes(desc));
        made_as(PIPELINE_KIND, iid, detail, out, |object| Pipeline {
            object,
            description: None,
            compute: true,
            program,
            mesh_gap: None,
        })
    })
}

/// `CreatePipelineState(&{size, stream}, riid, out)`, the stream form: a
/// typed pipeline that names its methods and keeps the number of its
/// description.
// shortcut: as `create_pipeline_state`; the stream is parsed only to report
// its shaders and describe it for its draws, build the host pipeline from
// that parse next (docs/shader-draw-form.md §8 step 6).
extern "win64" fn create_pipeline_state_stream(
    _this: *const Object,
    desc: *const [u64; 2],
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    timed(Work::GraphicsCreate, || {
        let [size, stream] = bytes(desc.cast::<[u8; 16]>()).map_or([0; 2], |b| {
            [0, 8].map(|o| u64::from_le_bytes(b[o..o + 8].try_into().unwrap()))
        });
        let (lines, description, mesh_gap) = shaders::of_stream(stream, size);
        for line in lines {
            eprintln!("[shader] {line}");
        }
        let detail = format!("from a {size:#x}-byte stream at {stream:#x}");
        made_as(PIPELINE_KIND, iid, detail, out, |object| Pipeline {
            object,
            description,
            compute: false,
            program: None,
            mesh_gap,
        })
    })
}

// shortcut: one frame clock and token count for the process, as there is
// one output; give each output its own when a title sets more than one
// (step 3).
/// The frame clock's interval in microseconds: the title's
/// `set_frame_interval`, 30 Hz until it sets one. A frame wait may keep a
/// shorter one under [`FRAME_HZ_SWITCH`].
static FRAME_MICROS: AtomicU64 = AtomicU64::new(33_333);
/// When the next frame-token wait may return.
static NEXT_FRAME: Mutex<Option<Instant>> = Mutex::new(None);
/// The last frame token handed out.
static TOKENS: AtomicU64 = AtomicU64::new(0);

/// Switch for the frame clock's rate, frames a second, to measure how fast
/// the host can go past the title's interval.
const FRAME_HZ_SWITCH: &str = "ANACONDA_FRAME_HZ";

/// Microseconds in a second, to turn [`FRAME_HZ_SWITCH`]'s rate into an
/// interval.
const MICROS_PER_SECOND: u64 = 1_000_000;

/// The shortest interval [`FRAME_HZ_SWITCH`] can ask for: a rate past a
/// million frames a second would give an interval of 0, which makes the
/// clock no clock at all.
const MIN_FRAME_MICROS: u64 = 1;

/// [`FRAME_HZ_SWITCH`]'s rate, read once. A run whose switches do not
/// parse keeps the title's interval.
fn frame_hz() -> u64 {
    static HZ: OnceLock<u64> = OnceLock::new();
    *HZ.get_or_init(|| {
        anaconda_switch::Switches::from_env().map_or(0, |switches| switches.count(FRAME_HZ_SWITCH))
    })
}

/// The interval `hz` asks a frame wait to keep, in microseconds, when it
/// is shorter than the title's; `None` keeps the title's. `hz` 0 asks for
/// nothing, and a rate never lengthens the interval, so the switch cannot
/// slow the title down. One answer for the wait that counts the hatch and
/// the log line that names it, so the two cannot disagree.
fn shortened_frame_micros(title_micros: u64, hz: u64) -> Option<u64> {
    if hz == 0 {
        return None;
    }
    let asked = (MICROS_PER_SECOND / hz).max(MIN_FRAME_MICROS);
    (asked < title_micros).then_some(asked)
}

/// When a frame wait asked `now` returns, and when the next one may: one
/// interval after the last, or now if the title is behind (no catching up).
fn frame_deadline(next: Option<Instant>, now: Instant, interval: Duration) -> (Instant, Instant) {
    let due = next.map_or(now, |n| n.max(now));
    (due, due + interval)
}

/// The console's device method 80 `(op, timeout, 0, op 0's 2, token)`,
/// once each a frame (run 46): op 0 writes a new frame token through
/// `token`; op 2 waits on the token `token` holds, with the timeout, before
/// the title presents. The tokens are not objects: the title never releases
/// them.
// shortcut: op 2 waits for all of the host's work so far and the writes
// after it, then for the frame clock, not for the GPU work the token stands
// for; wait for that work's fence when tokens are tied to it (step 3).
extern "win64" fn device_80(
    this: *const Object,
    op: u32,
    _timeout: u32,
    _c: u32,
    _d: u32,
    token: *mut u64,
) -> u32 {
    if token.is_null() {
        return E_POINTER;
    }
    match op {
        0 => {
            // SAFETY: the title's token, not null.
            unsafe { *token = TOKENS.fetch_add(1, Ordering::Relaxed) + 1 };
        }
        2 => {
            trace::mark(DEVICE_KIND, DEVICE_80, this as usize, &[]);
            // The frame's work and the writes after it are done before the
            // title presents, as when each execute blocked to its end.
            // shortcut: stops of executes after the title's last frame wait
            // (or a queue wait) are not counted; settle in the run's end
            // report once that may wait for the GPU without risk of a hang.
            with_run(|r| {
                r.hatches.add(Hatch::GraphicsNotServed);
                finish_work(r);
            });
            let title_micros = FRAME_MICROS.load(Ordering::Relaxed);
            let micros = match shortened_frame_micros(title_micros, frame_hz()) {
                Some(shorter) => {
                    with_run(|r| r.hatches.add(Hatch::FrameIntervalShortened));
                    shorter
                }
                None => title_micros,
            };
            let interval = Duration::from_micros(micros);
            let due = {
                let mut next = NEXT_FRAME.lock().unwrap_or_else(|e| e.into_inner());
                let (due, after) = frame_deadline(*next, Instant::now(), interval);
                *next = Some(after);
                due
            };
            std::thread::sleep(due.saturating_duration_since(Instant::now()));
        }
        _ => {
            let args = [op as usize, 0, token as usize, 0, 0, 0, 0, 0];
            return not_served(DEVICE_KIND, DEVICE_80, this as usize, args, other_op());
        }
    }
    S_OK
}

/// An unserved op of method 80 in the trace. The frame waits share the
/// method's count, so the other ops keep their own: counted with the
/// waits, the first unserved op would not be one of the first calls.
fn other_op() -> trace::Seen {
    let before = OTHER_OPS.fetch_add(1, Ordering::Relaxed);
    trace::Seen {
        before,
        ..trace::seen(DEVICE_KIND, DEVICE_80)
    }
}

/// Calls so far of method 80 with an op the host does not serve.
static OTHER_OPS: AtomicU32 = AtomicU32::new(0);

/// A root signature: the object, then its layout when the blob was read,
/// which slot 40's handler checks root constants against.
#[repr(C)]
struct RootSignature {
    object: Object,
    layout: Option<RootLayout>,
}

/// `CreateRootSignature(nodeMask, bytes, size, riid, out)`.
extern "win64" fn create_root_signature(
    _this: *const Object,
    node_mask: u32,
    bytes: *const c_void,
    size: usize,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    let layout = root_layout(bytes as u64, size as u64);
    let read = layout
        .as_ref()
        .map_or_else(Clone::clone, ToString::to_string);
    made_as(
        ROOT_SIGNATURE_KIND,
        iid,
        format!("node mask {node_mask:#x}, {size} bytes, {read}"),
        out,
        |object| RootSignature {
            object,
            layout: layout.ok(),
        },
    )
}

/// The layout of the root signature object `id` made here, `None` when it
/// is not one or its blob was not read.
fn root_layout_of(id: u64) -> Option<&'static RootLayout> {
    let p = id as *const c_void;
    // SAFETY: its vtable is the root signature's, so it is one made here,
    // alive for the process.
    is_kind(p, ROOT_SIGNATURE_KIND)
        .then(|| unsafe { &*p.cast::<RootSignature>() })?
        .layout
        .as_ref()
}

/// The layout of the serialised root signature at `address`, or why it is
/// not read.
fn root_layout(address: u64, size: u64) -> Result<RootLayout, String> {
    let blob =
        shaders::title_bytes(address, size).ok_or("layout not read: the bytes are not readable")?;
    anaconda_pipeline::root_signature::parse(&blob).map_err(|e| format!("layout not read: {e}"))
}

/// A query heap: the object, then its description (the type, the number of
/// queries and the node mask) when it was read; list slots 28 to 30 check
/// it.
#[repr(C)]
struct QueryHeap {
    object: Object,
    desc: Option<[u32; 3]>,
}

/// `CreateQueryHeap(desc, riid, out)`.
extern "win64" fn create_query_heap(
    _this: *const Object,
    desc: *const [u32; 3],
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    // SAFETY: the title's description, when not null.
    let desc = unsafe { desc.as_ref() }.copied();
    made_as(
        QUERY_HEAP_KIND,
        iid,
        format!("description {desc:?}"),
        out,
        |object| QueryHeap { object, desc },
    )
}

/// A command signature: the object, then the argument types its
/// description names, when they were read; slot 61's handler checks them.
#[repr(C)]
struct CommandSignature {
    object: Object,
    arguments: Option<Vec<u32>>,
}

/// Bytes of the head of a `D3D12_COMMAND_SIGNATURE_DESC` read: the u32
/// byte stride, the u32 argument count, then the pointer to the arguments.
const COMMAND_SIGNATURE_DESC_BYTES: usize = 16;
/// Where the head holds the argument count and the arguments' pointer.
const ARGUMENT_COUNT_AT: usize = 4;
const ARGUMENTS_AT: usize = 8;
/// Bytes of one `D3D12_INDIRECT_ARGUMENT_DESC`: the u32 type, then a union
/// of up to three u32.
const ARGUMENT_DESC_BYTES: usize = 16;
/// The most arguments read from one description. It bounds the copy; run
/// 182 logged one in every signature.
const ARGUMENTS_MAX: u32 = 16;

/// `CreateCommandSignature(desc, rootSignature, riid, out)`.
extern "win64" fn create_command_signature(
    _this: *const Object,
    desc: *const [u8; COMMAND_SIGNATURE_DESC_BYTES],
    root: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    let desc = bytes(desc);
    let arguments = desc.and_then(argument_types);
    made_as(
        COMMAND_SIGNATURE_KIND,
        iid,
        format!("description {desc:02x?}, argument types {arguments:?}, root signature {root:p}"),
        out,
        |object| CommandSignature { object, arguments },
    )
}

/// The type of each argument the description head `desc` points at, when
/// it names 1 to [`ARGUMENTS_MAX`] readable ones.
fn argument_types(desc: [u8; COMMAND_SIGNATURE_DESC_BYTES]) -> Option<Vec<u32>> {
    let count = anaconda_memory::list::u32_at(&desc, ARGUMENT_COUNT_AT);
    let at = anaconda_memory::list::u64_at(&desc, ARGUMENTS_AT);
    let records = list::counted(count, ARGUMENTS_MAX, ARGUMENT_DESC_BYTES, at)?;
    let types = records.chunks_exact(ARGUMENT_DESC_BYTES);
    Some(types.map(|a| anaconda_memory::list::u32_at(a, 0)).collect())
}

/// The console's physical-page range registration: taken, kept for the
/// queue's page mappings (docs/shader-draw-form.md §12.4 step 60) when
/// its values make a range, and named with what the host holds there.
// shortcut: the GPU is not told of the range and `out` is left as the
// title set it; the translator maps the range for the GPU (step 2).
extern "win64" fn register_page_range(
    _this: *const Object,
    address: u64,
    pages: u64,
    _out: *mut c_void,
) -> u32 {
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    eprintln!(
        "[graphics] physical page range at {address:#x}, {pages:#x} pages, {}",
        registration_line(address, pages)
    );
    S_OK
}

/// What the registration of `pages` pages at `address` kept, and what the
/// host holds there: whether its first page is CPU-readable tells a plain
/// commit from a range with no views.
fn registration_line(address: u64, pages: u64) -> String {
    match crate::physical::register(address, pages) {
        Ok(held) => format!(
            "registered: {held}, first page CPU-readable: {}",
            shaders::title_readable(address, crate::physical::PAGE)
        ),
        Err(why) => format!("not kept: {why}"),
    }
}

/// A texture computer: the object, then the description it was made for.
#[repr(C)]
struct TextureComputer {
    object: Object,
    desc: [u8; DESCRIPTION_BYTES],
}

/// The console's texture computer: `XGCreateTextureComputer(desc, out)`
/// (run 37's call site).
// shortcut: the computer answers texel offsets and plane 0's layout
// (`texel_offset`, `resource_layout`) and copies
// every mode but the 64 KiB tiled one into the rows layout, the layout this
// program sizes every other resource in (`footprint`); a tiled texture gets no data,
// counted. Modes 2, 5 and 9 take the console's swizzle when `anaconda-texture`
// holds its bit patterns and `footprint` its sizes (step 6).
extern "win64" fn xg_create_texture_computer(
    desc: *const [u8; DESCRIPTION_BYTES],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    eprintln!(
        "[graphics] {} made for interface None, description {:02x?}",
        KINDS[TEXTURE_COMPUTER_KIND],
        bytes(desc)
    );
    let computer: &'static TextureComputer = kept(
        TEXTURE_COMPUTER_KIND,
        TextureComputer {
            object: Object::new(&VTABLES[TEXTURE_COMPUTER_KIND]),
            desc: bytes(desc).unwrap_or([0; DESCRIPTION_BYTES]),
        },
    );
    // SAFETY: the title's out-pointer, not null.
    unsafe { *out = (computer as *const TextureComputer).cast() };
    S_OK
}

/// A texture computer's copy into one subresource: the source's rows go to
/// the subresource's place in the packed rows at `destination`, the
/// resource's first byte, whatever mode the texture names but the 64 KiB
/// tiled one (see `xg_create_texture_computer`). A copy that cannot be done
/// (a tiled layout, a format with no size, a second plane, a subresource the texture
/// does not have, pitches smaller than the rows) copies nothing, is named
/// on stderr and is counted. The pitches are 32-bit: the title stores only
/// the low half of their stack slots (run 44).
extern "win64" fn copy_into_subresource(
    this: *const TextureComputer,
    destination: *mut u8,
    plane: u32,
    subresource: u32,
    source: *const u8,
    row_pitch: u32,
    slice_pitch: u32,
) -> u32 {
    let (row_pitch, slice_pitch) = (u64::from(row_pitch), u64::from(slice_pitch));
    // SAFETY: an object `xg_create_texture_computer` made.
    let desc = Description::from_bytes(unsafe { &(*this).desc });
    let place = match (Layout::from_field(desc.layout), texel(desc.format)) {
        (Ok(Layout::Unspecified), Some(texel)) if plane == 0 => {
            Rows::new(&desc, texel).subresource(subresource)
        }
        (Ok(Layout::Mode(mode)), Some(texel)) if plane == 0 && mode != TILES_64K_MODE => {
            Rows::new(&desc, texel).subresource(subresource)
        }
        _ => None,
    };
    let lengths = place.and_then(|place| {
        // A slice is at most `isize::MAX` bytes.
        let len = |bytes: u64| isize::try_from(bytes).ok().map(isize::unsigned_abs);
        let source_len = len(place.source_len(row_pitch, slice_pitch)?)?;
        let end = len(place.offset.checked_add(place.size())?)?;
        Some((place, source_len, end))
    });
    let Some((place, source_len, end)) = lengths.filter(|_| !destination.is_null()) else {
        with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
        eprintln!(
            "[graphics] texture computer copy not done: plane {plane}, subresource \
             {subresource}, row pitch {row_pitch:#x}, slice pitch {slice_pitch:#x}, {desc:?}"
        );
        return S_OK;
    };
    if source_len == 0 {
        return S_OK;
    }
    if source.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title's source holds its rows at the pitches it gave, and
    // its destination holds the resource, whose size it had from this
    // program (`footprint`, the same packed rows).
    let (source, resource) = unsafe {
        (
            std::slice::from_raw_parts(source, source_len),
            std::slice::from_raw_parts_mut(destination, end),
        )
    };
    place
        .copy_in(source, row_pitch, slice_pitch, resource)
        .expect("the lengths are the subresource's own");
    S_OK
}

/// A texture computer's texel offset (`this`, `plane`, `mip`, `x`, `y`,
/// `slice`; run 84's call site): the byte offset of the element holding
/// texel (x, y) in the packed rows, the layout `copy_into_subresource`
/// writes, so the title reads back what it wrote. A 3D texture's `slice` is
/// its layer. Other planes and the 64 KiB tiled mode answer 0, counted.
/// Each argument is read as 32 bits: the title passes 32-bit values, and
/// a register's upper half is then whatever was left there (run 93: slice
/// 0x1_0000_0000 for slice 0, the answer 0, then a read through a bad
/// pointer in the caller).
extern "win64" fn texel_offset(
    this: *const TextureComputer,
    plane: u64,
    mip: u64,
    x: u64,
    y: u64,
    slice: u64,
) -> u64 {
    let [plane, mip, x, y, slice] = [plane, mip, x, y, slice].map(|v| u64::from(v as u32));
    // SAFETY: an object `xg_create_texture_computer` made.
    let desc = Description::from_bytes(unsafe { &(*this).desc });
    let rows = match (Layout::from_field(desc.layout), texel(desc.format)) {
        (Ok(Layout::Unspecified), Some(t)) if plane == 0 => Some((Rows::new(&desc, t), t)),
        (Ok(Layout::Mode(mode)), Some(t)) if plane == 0 && mode != TILES_64K_MODE => {
            Some((Rows::new(&desc, t), t))
        }
        _ => None,
    };
    let three_d = desc.is_3d();
    let place = rows.and_then(|(rows, t)| {
        let mips = u64::from(desc.mip_count());
        let (array, layer) = if three_d { (0, slice) } else { (slice, 0) };
        let index = u32::try_from(array.checked_mul(mips)?.checked_add(mip)?).ok()?;
        let sub = rows.subresource(index).filter(|_| mip < mips)?;
        let element = u64::from(t.element_bytes()) * u64::from(desc.samples);
        let (ex, ey) = match t.block {
            true => (x / 4, y / 4),
            false => (x, y),
        };
        layer
            .checked_mul(sub.rows)?
            .checked_add(ey)?
            .checked_mul(sub.row_bytes)?
            .checked_add(ex.checked_mul(element)?)?
            .checked_add(sub.offset)
    });
    place.unwrap_or_else(|| {
        with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
        eprintln!(
            "[graphics] texture computer texel offset not answered: plane {plane}, mip {mip}, \
             ({x}, {y}), slice {slice}, {desc:?}; 0 given"
        );
        0
    })
}

/// A texture computer's layout query: fills `buffer` with plane 0's packed
/// rows, the layout `copy_into_subresource` writes and `texel_offset`
/// reads. The title reads only these (static 97), all from the start of
/// the resource:
/// - plane record +0x10: the bytes between array slices;
/// - mip entry +0x0: the mip's bytes; +0x8: its offset in slice 0;
///   +0x10: the bytes between its depth layers; +0x1c (32-bit): the bytes
///   between its rows.
///
/// Everything else is zero. Without this the title took a mip's base and
/// row stride from its stack and wrote floats through them (runs 90g, 94
/// and 95: faults at title+0x3259358 and title+0x55bb139). Other planes
/// and the 64 KiB tiled mode are left zero, counted.
extern "win64" fn resource_layout(this: *const TextureComputer, buffer: *mut u8) -> u32 {
    if buffer.is_null() {
        return E_POINTER;
    }
    // SAFETY: an object `xg_create_texture_computer` made.
    let desc = Description::from_bytes(unsafe { &(*this).desc });
    // SAFETY: the title's buffer, 0x1b40 bytes at both call sites.
    let out = unsafe { std::slice::from_raw_parts_mut(buffer, LAYOUT_BYTES) };
    out.fill(0);
    let rows = match (Layout::from_field(desc.layout), texel(desc.format)) {
        (Ok(Layout::Unspecified), Some(t)) => Some(Rows::new(&desc, t)),
        (Ok(Layout::Mode(mode)), Some(t)) if mode != TILES_64K_MODE => Some(Rows::new(&desc, t)),
        _ => None,
    };
    let Some(rows) = rows else {
        with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
        eprintln!("[graphics] texture computer layout not answered: {desc:?}; zeros given");
        return S_OK;
    };
    let mips = desc.mip_count().min(LAYOUT_MIP_COUNT as u32);
    let put =
        |out: &mut [u8], at: usize, bytes: &[u8]| out[at..at + bytes.len()].copy_from_slice(bytes);
    let mut slice = 0u64;
    for mip in 0..mips {
        let Some(sub) = rows.subresource(mip) else {
            break;
        };
        slice = sub.offset.saturating_add(sub.size());
        let at = LAYOUT_PLANES + LAYOUT_MIPS + mip as usize * LAYOUT_MIP_BYTES;
        let row = u32::try_from(sub.row_bytes).unwrap_or(u32::MAX);
        put(out, at, &sub.size().to_le_bytes());
        put(out, at + 0x8, &sub.offset.to_le_bytes());
        put(
            out,
            at + 0x10,
            &sub.row_bytes.saturating_mul(sub.rows).to_le_bytes(),
        );
        put(out, at + 0x1c, &row.to_le_bytes());
    }
    put(out, LAYOUT_PLANES + 0x10, &slice.to_le_bytes());
    S_OK
}

/// A texture computer's tiled-resource query: the computer's texture's
/// 64 KiB tiles, for the 64 KiB tile mode, written as D3D12 writes them
/// (`D3D12_PACKED_MIP_INFO`, `D3D12_TILE_SHAPE`, and one
/// `D3D12_SUBRESOURCE_TILING` per mip from `first`, as many as
/// `*subresources` asks and the texture has, that count written back). For
/// any other texture it writes nothing but zero counts, names the call on
/// stderr and counts it. Null out-pointers are skipped, as D3D12 allows.
extern "win64" fn get_resource_tiling(
    this: *const TextureComputer,
    tile_count: *mut u32,
    packed: *mut u8,
    shape: *mut u8,
    subresources: *mut u32,
    first: u32,
    tilings: *mut u8,
) -> u32 {
    // SAFETY: an object `xg_create_texture_computer` made.
    let desc = Description::from_bytes(unsafe { &(*this).desc });
    let tiles = match (Layout::from_field(desc.layout), texel(desc.format)) {
        (Ok(Layout::Mode(TILES_64K_MODE)), Some(texel)) => Tiles::new(&desc, texel),
        _ => None,
    };
    let Some(tiles) = tiles else {
        with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
        eprintln!("[graphics] texture computer tiling not answered: {desc:?}");
        // SAFETY: the title's out values, each when not null.
        unsafe {
            if let Some(count) = tile_count.as_mut() {
                *count = 0;
            }
            if let Some(count) = subresources.as_mut() {
                *count = 0;
            }
        }
        return S_OK;
    };
    // SAFETY: the title's out values, each when not null, at the sizes of
    // the D3D12 structures; `tilings` holds `*subresources` of them.
    unsafe {
        if let Some(count) = tile_count.as_mut() {
            *count = tiles.count;
        }
        if !packed.is_null() {
            let p = tiles.packed;
            packed
                .cast::<PackedMipInfo>()
                .write_unaligned(PackedMipInfo {
                    standard: p.standard,
                    packed: p.packed,
                    tiles: p.tiles,
                    start: p.start,
                });
        }
        if !shape.is_null() {
            let t = tiles.shape;
            shape
                .cast::<[u32; 3]>()
                .write_unaligned([t.width, t.height, t.depth]);
        }
        if let Some(count) = subresources.as_mut() {
            let wanted = tiles.subresources.get(first as usize..).unwrap_or_default();
            let written = wanted.len().min(*count as usize);
            if !tilings.is_null() {
                let to = tilings.cast::<SubresourceTiling>();
                for (i, mip) in wanted[..written].iter().enumerate() {
                    to.add(i).write_unaligned(SubresourceTiling {
                        width: mip.width,
                        height: mip.height,
                        depth: mip.depth,
                        start: mip.start,
                    });
                }
            }
            *count = written as u32;
        }
    }
    S_OK
}

/// `D3D12_PACKED_MIP_INFO`.
#[repr(C)]
struct PackedMipInfo {
    standard: u8,
    packed: u8,
    tiles: u32,
    start: u32,
}

/// `D3D12_SUBRESOURCE_TILING`.
#[repr(C)]
struct SubresourceTiling {
    width: u32,
    height: u16,
    depth: u16,
    start: u32,
}

/// `D3D12_SUBRESOURCE_TILING`'s bytes.
const SUBRESOURCE_TILING_BYTES: usize = std::mem::size_of::<SubresourceTiling>();
const _: () = assert!(std::mem::size_of::<PackedMipInfo>() == 12 && SUBRESOURCE_TILING_BYTES == 12);

/// `XGSuggestSwizzleMode(..)`: the linear mode ([`ROWS_MODE`]), written to its out
/// value (run 37: the third argument), counted.
extern "win64" fn xg_suggest_swizzle_mode(_a: usize, _b: usize, out: *mut u32) -> u32 {
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    // SAFETY: the title's out value, when not null.
    if let Some(out) = unsafe { out.as_mut() } {
        *out = u32::from(ROWS_MODE);
    }
    S_OK
}

/// `D3D12_HEAP_PROPERTIES`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct HeapProperties {
    heap_type: u32,
    cpu_page: u32,
    memory_pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

/// `GetCustomHeapProperties(nodeMask, heapType)`. It returns the structure,
/// which the console's calling convention passes as a buffer in the first
/// register, before `this`; the answer is the buffer.
// shortcut: answers as a cache-coherent UMA adapter does (every heap in
// L0; default not CPU-visible, upload write-combined, readback
// write-back), counted; take the answer from the host adapter when the
// translator serves heaps (step 3).
extern "win64" fn get_custom_heap_properties(
    ret: *mut HeapProperties,
    _this: *const Object,
    nodes: u32,
    heap_type: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const L0: u32 = 1;
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    // DEFAULT, UPLOAD, READBACK: NOT_AVAILABLE, WRITE_COMBINE, WRITE_BACK.
    let answer = match heap_type {
        1..=3 => HeapProperties {
            heap_type: CUSTOM,
            cpu_page: heap_type,
            memory_pool: L0,
            creation_nodes: nodes,
            visible_nodes: nodes,
        },
        _ => HeapProperties::default(),
    };
    // SAFETY: the title's return buffer, when not null.
    if let Some(ret) = unsafe { ret.as_mut() } {
        *ret = answer;
    }
    ret
}

/// The console's `CreateCommandList(desc, allocator, state, riid, out)`.
extern "win64" fn create_command_list(
    _this: *const Object,
    desc: *const [u8; LIST_DESC_BYTES],
    allocator: *const c_void,
    state: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    let detail = format!(
        "description {:02x?}, allocator {allocator:p}, state {state:p}",
        bytes(desc)
    );
    made_as(LIST_KIND, iid, detail, out, list::List::new)
}

/// A command list's `Close()`: the recording is kept for the queue.
extern "win64" fn close(this: *const Object) -> u32 {
    closed(this, CLOSE)
}

/// The console's list reset: the recording is dropped.
extern "win64" fn reset(this: *const list::List) -> u32 {
    list::clear(this);
    closed(this.cast(), LIST_RESET_X)
}

/// A close or reset (method `slot`) of the list `this`. Each one is checked
/// for fields the title's inline methods wrote, so a run shows whether a
/// list keeps its commands there (§8 step 6 of docs/shader-draw-form.md):
/// run 42 saw fields written, and the report of run 59 saw none in the
/// first eight close or reset calls. The first ones with a field set are
/// named, and every one in a frame whose every call is logged.
// shortcut: logged, never read; serve the fields once a run has named them.
fn closed(this: *const Object, slot: usize) -> u32 {
    let seen = trace::mark(LIST_KIND, slot, this as usize, &[]);
    // SAFETY: a list this module made, alive for the process.
    let fields = fields_of(unsafe { &*this });
    let with_fields = fields.iter().any(|&field| field != 0)
        && CLOSES_WITH_FIELDS.fetch_add(1, Ordering::Relaxed) < CLOSES_LOGGED;
    if seen.ordered || with_fields {
        eprintln!(
            "[graphics] frame {}: list {this:p} method {slot} (close or reset); fields set: {}",
            seen.frame,
            set_fields(&fields)
        );
    }
    S_OK
}

/// Closes and resets with a field set that are named on stderr.
const CLOSES_LOGGED: usize = 8;
/// Closes and resets so far that found a list field set.
static CLOSES_WITH_FIELDS: AtomicUsize = AtomicUsize::new(0);

/// The fields of `object` after its vtable, as they are now.
fn fields_of(object: &Object) -> Vec<u64> {
    let fields = object._fields.iter();
    fields.map(|f| f.load(Ordering::Relaxed)).collect()
}

/// The nonzero `fields` of an object, by byte offset past its vtable.
fn set_fields(fields: &[u64]) -> String {
    let set: Vec<String> = (8..)
        .step_by(8)
        .zip(fields)
        .filter(|(_, v)| **v != 0)
        .map(|(at, v)| format!("+{at:#x}={v:#x}"))
        .collect();
    if set.is_empty() {
        "none".into()
    } else {
        set.join(" ")
    }
}

/// `GetDescriptorHandleIncrementSize(type)`: the console GPU's own
/// descriptor sizes for the two shader-visible types (an image resource
/// descriptor is 32 bytes, a sampler 16), so descriptors the title writes
/// itself keep their layout.
// shortcut: render target, depth and the console's type 4 get 32 bytes,
// room for the host's own handle, counted; take them from the console's
// documented sizes when the translator serves those views (step 3).
extern "win64" fn get_descriptor_handle_increment_size(
    _this: *const Object,
    heap_type: u32,
) -> u32 {
    increment(heap_type)
}

/// Bytes per descriptor of `heap_type`, counting `GraphicsNotServed` for
/// a heap type other than views and samplers.
fn increment(heap_type: u32) -> u32 {
    if heap_type != 0 && heap_type != SAMPLER_HEAP {
        with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    }
    descriptor_bytes(heap_type)
}

/// The sampler descriptor heap type.
const SAMPLER_HEAP: u32 = 1;

/// Bytes per descriptor of `heap_type`: a heap's count times it is the
/// span slot 32 records (§12.4 step 43). Counts nothing.
fn descriptor_bytes(heap_type: u32) -> u32 {
    if heap_type == SAMPLER_HEAP {
        16
    } else {
        32
    }
}

/// The device's frame interval: the frame clock that device method 80's
/// waits keep (run 46), named.
// shortcut: the period is taken and not used, and no frame event is raised
// at the interval yet, counted (step 3).
extern "win64" fn set_frame_interval(
    _this: *const Object,
    output: *const c_void,
    micros: u32,
    period: u32,
    flags: u32,
) -> u32 {
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    eprintln!(
        "[graphics] frame interval {micros} us, period {period}, flags {flags:#x}, \
         output {output:p}"
    );
    if micros > 0 {
        FRAME_MICROS.store(u64::from(micros), Ordering::Relaxed);
        let hz = frame_hz();
        if let Some(kept) = shortened_frame_micros(u64::from(micros), hz) {
            eprintln!(
                "[graphics] frame interval kept at {kept} us, not {micros} us: \
                 {FRAME_HZ_SWITCH}={hz}, each frame wait so shortened counts \
                 FrameIntervalShortened"
            );
        }
    }
    S_OK
}

/// A frame event scheduled on the device, taken and named.
// shortcut: as `set_frame_interval`, no event is raised yet (step 3).
extern "win64" fn schedule_frame_event(
    _this: *const Object,
    kind: u32,
    offset_micros: u32,
    allowed: *const c_void,
    flags: u32,
) -> u32 {
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    eprintln!(
        "[graphics] frame event {kind} scheduled at offset {offset_micros} us, \
         allowed periods {allowed:p}, flags {flags:#x}"
    );
    S_OK
}

macro_rules! vtable {
    ($k:expr; $($n:literal)*) => {
        Vtable([$(method::<{ $k }, $n> as *const (),)*])
    };
}

/// A `K` object's vtable: `AddRef` and `Release` served, every other slot
/// named.
const fn kind_vtable<const K: usize>() -> Vtable {
    let mut v = vtable!(K; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 164 165 166 167 168 169 170 171 172 173 174 175 176 177 178 179 180 181 182 183 184 185 186 187 188 189 190 191 192 193 194 195 196 197 198 199 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219 220 221 222 223 224 225 226 227 228 229 230 231 232 233 234 235 236 237 238 239 240 241 242 243 244 245 246 247 248 249 250 251 252 253 254 255);
    v.0[ADD_REF] = one_reference as *const ();
    v.0[RELEASE] = one_reference as *const ();
    v
}

const fn device_vtable() -> Vtable {
    let mut v = kind_vtable::<DEVICE_KIND>();
    v.0[CREATE_COMMAND_QUEUE] = create_command_queue::<CREATE_COMMAND_QUEUE> as *const ();
    v.0[CREATE_COMMAND_ALLOCATOR] = create_command_allocator as *const ();
    v.0[CREATE_FENCE] = create_fence as *const ();
    v.0[CREATE_COMMAND_QUEUE_X] = create_command_queue::<CREATE_COMMAND_QUEUE_X> as *const ();
    v.0[GET_CUSTOM_HEAP_PROPERTIES] = get_custom_heap_properties as *const ();
    v.0[CREATE_COMMAND_LIST_X] = create_command_list as *const ();
    v.0[SET_FRAME_INTERVAL] = set_frame_interval as *const ();
    v.0[CREATE_RESOURCE_AT_ADDRESS] = create_resource_at_address as *const ();
    v.0[CREATE_COMMITTED_RESOURCE] = create_committed_resource as *const ();
    v.0[CREATE_COMMITTED_RESOURCE_PC] = create_committed_resource_pc as *const ();
    v.0[GET_RESOURCE_ALLOCATION_INFO] = get_resource_allocation_info as *const ();
    v.0[GET_RESOURCE_ALLOCATION_INFO1] = get_resource_allocation_info1 as *const ();
    v.0[CREATE_ROOT_SIGNATURE] = create_root_signature as *const ();
    v.0[CREATE_QUERY_HEAP] = create_query_heap as *const ();
    v.0[CREATE_COMMAND_SIGNATURE] = create_command_signature as *const ();
    v.0[REGISTER_PAGE_RANGE] = register_page_range as *const ();
    v.0[CREATE_DESCRIPTOR_HEAP] = create_descriptor_heap as *const ();
    v.0[GET_DESCRIPTOR_HANDLE_INCREMENT_SIZE] = get_descriptor_handle_increment_size as *const ();
    v.0[SCHEDULE_FRAME_EVENT] = schedule_frame_event as *const ();
    v.0[DEVICE_80] = device_80 as *const ();
    v.0[CREATE_VIEW_AT_ADDRESS] = view::create_view_at_address as *const ();
    v.0[CREATE_SHADER_RESOURCE_VIEW] = view::create_shader_resource_view as *const ();
    v.0[CREATE_UNORDERED_ACCESS_VIEW] = view::create_unordered_access_view as *const ();
    v.0[CREATE_RENDER_TARGET_VIEW] = view::create_render_target_view as *const ();
    v.0[CREATE_DEPTH_STENCIL_VIEW] = view::create_depth_stencil_view as *const ();
    v.0[CREATE_PIPELINE_STATE] = create_pipeline_state as *const ();
    v.0[CREATE_PIPELINE_STATE_STREAM] = create_pipeline_state_stream as *const ();
    v
}

const fn queue_vtable() -> Vtable {
    let mut v = kind_vtable::<QUEUE_KIND>();
    v.0[QUEUE_SIGNAL] = queue_signal as *const ();
    v.0[QUEUE_WAIT] = queue_wait as *const ();
    v.0[GET_TIMESTAMP_FREQUENCY] = get_timestamp_frequency as *const ();
    v.0[EXECUTE_COMMAND_LISTS] = queue::execute_command_lists as *const ();
    v.0[pages::QUEUE_PAGE_MAPPINGS] = queue::queue_page_mappings as *const ();
    v
}

const fn fence_vtable() -> Vtable {
    let mut v = kind_vtable::<FENCE_KIND>();
    v.0[GET_COMPLETED_VALUE] = get_completed_value as *const ();
    v.0[FENCE_SIGNAL] = fence_signal as *const ();
    v.0[COMPLETED_VALUE_ADDRESS] = completed_value_address as *const ();
    v
}

const fn heap_vtable() -> Vtable {
    let mut v = kind_vtable::<HEAP_KIND>();
    v.0[GET_DESC] = heap_desc as *const ();
    v.0[GET_CPU_START] = heap_start as *const ();
    v.0[GET_GPU_START] = heap_start as *const ();
    v
}

const fn resource_vtable() -> Vtable {
    let mut v = kind_vtable::<RESOURCE_KIND>();
    v.0[ADD_REF] = resource_add_ref as *const ();
    v.0[RELEASE] = resource_release as *const ();
    v.0[MAP] = map as *const ();
    v.0[UNMAP] = unmap as *const ();
    v.0[GET_RESOURCE_DESC] = get_resource_desc as *const ();
    v.0[GET_GPU_VIRTUAL_ADDRESS] = get_gpu_virtual_address as *const ();
    v
}

const fn texture_computer_vtable() -> Vtable {
    let mut v = kind_vtable::<TEXTURE_COMPUTER_KIND>();
    v.0[COPY_INTO_SUBRESOURCE] = copy_into_subresource as *const ();
    v.0[GET_RESOURCE_TILING] = get_resource_tiling as *const ();
    v.0[TEXEL_OFFSET] = texel_offset as *const ();
    v.0[RESOURCE_LAYOUT] = resource_layout as *const ();
    v
}

const fn list_vtable() -> Vtable {
    let mut v = kind_vtable::<LIST_KIND>();
    v.0[CLOSE] = close as *const ();
    v.0[LIST_RESET_X] = reset as *const ();
    v.0[DRAW_INSTANCED] = list::draw_instanced as *const ();
    v.0[DRAW_INDEXED_INSTANCED] = list::draw_indexed_instanced as *const ();
    v.0[RS_SET_VIEWPORTS] = list::set_viewports as *const ();
    v.0[RS_SET_SCISSOR_RECTS] = list::set_scissor_rects as *const ();
    v.0[OM_SET_BLEND_FACTOR] = list::set_blend_factor as *const ();
    v.0[SET_PIPELINE_STATE] = list::set_pipeline_state as *const ();
    v.0[OM_SET_STENCIL_REF] = list::set_stencil_ref as *const ();
    v.0[SET_DEPTH_BOUNDS] = list::set_depth_bounds as *const ();
    v.0[SET_PIPELINE_BIT] = list::set_pipeline_bit as *const ();
    v.0[SET_STATE_BYTES] = list::set_state_bytes as *const ();
    v.0[CLEAR_BRACKET] = list::clear_bracket as *const ();
    v.0[SET_SAMPLE_MASK] = list::set_sample_mask as *const ();
    v.0[IA_SET_VERTEX_BUFFERS] = list::set_vertex_buffers as *const ();
    v.0[IA_SET_INDEX_BUFFER] = list::set_index_buffer as *const ();
    v.0[OM_SET_RENDER_TARGETS] = list::set_render_targets as *const ();
    v.0[SET_DESCRIPTOR_HEAPS] = list::set_descriptor_heaps as *const ();
    v.0[SET_COMPUTE_ROOT_SIGNATURE] = list::set_compute_root_signature as *const ();
    v.0[SET_GRAPHICS_ROOT_SIGNATURE] = list::set_graphics_root_signature as *const ();
    v.0[SET_GRAPHICS_ROOT_32BIT_CONSTANTS] = list::set_graphics_root_constants as *const ();
    v.0[SET_COMPUTE_ROOT_32BIT_CONSTANTS] = list::set_compute_root_constants as *const ();
    v.0[CLEAR_RENDER_TARGET_VIEW] = list::clear_render_target_view as *const ();
    v.0[CLEAR_DEPTH_STENCIL_VIEW] = list::clear_depth_stencil_view as *const ();
    v.0[DISPATCH] = list::dispatch as *const ();
    v.0[IA_SET_PRIMITIVE_TOPOLOGY] = list::set_primitive_topology as *const ();
    v.0[SET_COMPUTE_ROOT_DESCRIPTOR_TABLE] = list::set_compute_root_descriptor_table as *const ();
    v.0[SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE] = list::set_graphics_root_descriptor_table as *const ();
    v.0[SET_GRAPHICS_ROOT_VIEW] = list::set_graphics_root_view as *const ();
    v.0[WRITE_VALUE] = list::write_value as *const ();
    v.0[WRITE_TIMESTAMP] = list::write_timestamp as *const ();
    v.0[WAIT_MEMORY] = list::wait_memory as *const ();
    v.0[COPY_BUFFER_REGION] = list::copy_buffer_region as *const ();
    v.0[COPY_TEXTURE_REGION] = list::copy_texture_region as *const ();
    v.0[COPY_RESOURCE] = list::copy_resource as *const ();
    v.0[BARRIER] = list::barrier as *const ();
    v.0[RESOURCE_BARRIER] = list::resource_barrier as *const ();
    v.0[BEGIN_QUERY] = list::begin_query as *const ();
    v.0[END_QUERY] = list::end_query as *const ();
    v.0[RESOLVE_QUERY_DATA] = list::resolve_query_data as *const ();
    v.0[EXECUTE_INDIRECT] = list::execute_indirect as *const ();
    v.0[DISPATCH_MESH] = list::dispatch_mesh as *const ();
    v
}

/// Each kind's vtable, by kind.
static VTABLES: [Vtable; KINDS.len()] = [
    device_vtable(),
    queue_vtable(),
    kind_vtable::<ALLOCATOR_KIND>(),
    fence_vtable(),
    list_vtable(),
    resource_vtable(),
    heap_vtable(),
    kind_vtable::<ROOT_SIGNATURE_KIND>(),
    kind_vtable::<COMMAND_SIGNATURE_KIND>(),
    kind_vtable::<QUERY_HEAP_KIND>(),
    texture_computer_vtable(),
    kind_vtable::<PIPELINE_KIND>(),
];

/// The device-creation call `(adapter, parameters, riid, out)`: the one device,
/// for any interface, its parameters named on stderr.
// shortcut: any interface id is taken as the device interface and the
// parameters are only logged; check both when the translator serves the
// device (step 3).
extern "win64" fn create_device(
    _adapter: *const c_void,
    parameters: *const [u8; PARAMETER_BYTES],
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    eprintln!(
        "[graphics] device made for interface {:02x?}, parameters {:02x?}",
        bytes(iid),
        bytes(parameters)
    );
    // SAFETY: the title's out-pointer, not null.
    unsafe { *out = (&DEVICE as *const Object).cast() };
    S_OK
}

/// Serves the console's device-creation call.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        let name = slot.name.to_ascii_lowercase();
        if name == "d3d12_xs.dll!d3d12xboxcreatedevice"
            || name == "d3d12_x.dll!d3d12xboxcreatedevice"
        {
            // SAFETY: the console function's signature, no stack arguments,
            // and it lives as long as the program.
            unsafe { table.insert(&slot.name, create_device as *const ()) };
        }
        let xg: Option<*const ()> = match name.as_str() {
            "xg_xs.dll!xgcreatetexturecomputer" => Some(xg_create_texture_computer as *const ()),
            "xg_xs.dll!xgsuggestswizzlemode" => Some(xg_suggest_swizzle_mode as *const ()),
            _ => None,
        };
        if let Some(f) = xg {
            // SAFETY: as above: the signatures run 37's call sites showed.
            unsafe { table.insert(&slot.name, f) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::title_time::timed_here;

    #[test]
    fn a_heap_made_again_at_its_start_replaces_the_old_and_the_list_is_capped() {
        let span = |start, increment| view::HeapSpan {
            start,
            count: 4,
            increment,
        };
        let mut heaps = Vec::new();
        remember_heap(&mut heaps, span(0x1000, 32));
        remember_heap(&mut heaps, span(0x1000, 16));
        assert_eq!(heaps, [span(0x1000, 16)], "reused memory, newest kept");
        assert_eq!(view::slot_in(&heaps, 0x1030), Some((0x1000, 3)));
        for start in 0..HEAPS_KEPT as u64 {
            remember_heap(&mut heaps, span(0x10_0000 + start * 0x100, 32));
        }
        assert_eq!(heaps.len(), HEAPS_KEPT);
        assert!(!heaps.contains(&span(0x1000, 16)), "the oldest went");
        assert_eq!((descriptor_bytes(1), descriptor_bytes(2)), (16, 32));
    }

    pub(super) type Method = extern "win64" fn(
        *const Object,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) -> u32;

    fn slot(object: *const c_void, n: usize) -> *const () {
        // SAFETY: an object made here.
        unsafe { (*object.cast::<Object>()).vtable.0[n] }
    }

    fn call(object: *const c_void, n: usize) -> u32 {
        // SAFETY: an unserved slot takes `this` and eight words, so all
        // eight are passed; a served slot called here takes only `this`.
        let f: Method = unsafe { std::mem::transmute(slot(object, n)) };
        f(object.cast(), 1, 2, 3, 4, 5, 6, 7, 8)
    }

    #[test]
    fn the_device_is_given_and_its_unserved_methods_answer_not_implemented() {
        let mut device = std::ptr::null();
        let parameters = [7u8; PARAMETER_BYTES];
        assert_eq!(
            create_device(std::ptr::null(), &parameters, &[1; 16], &mut device),
            S_OK
        );
        assert_eq!(device, (&DEVICE as *const Object).cast());
        assert_eq!(
            create_device(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &mut device
            ),
            S_OK
        );
        assert_eq!(
            create_device(
                std::ptr::null(),
                &parameters,
                &[1; 16],
                std::ptr::null_mut()
            ),
            E_POINTER
        );
        for n in [0, 3, 24, SLOTS - 1] {
            assert_eq!(call(device, n), E_NOTIMPL, "{n}");
        }
        // AddRef and Release keep the device.
        // SAFETY: both take only `this`.
        let one: extern "win64" fn(*const Object) -> u32 =
            unsafe { std::mem::transmute(slot(device, RELEASE)) };
        assert_eq!(one(device.cast()), 1);
        assert_eq!(slot(device, ADD_REF), slot(device, RELEASE));
    }

    #[test]
    fn each_command_queue_is_its_own_object_with_unserved_methods() {
        // SAFETY: the served slot's signature.
        let create: extern "win64" fn(
            *const Object,
            *const [u8; QUEUE_DESC_BYTES],
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe {
            std::mem::transmute(slot(
                (&DEVICE as *const Object).cast(),
                CREATE_COMMAND_QUEUE,
            ))
        };
        let (mut a, mut b) = (std::ptr::null(), std::ptr::null());
        assert_eq!(
            create(&DEVICE, &[0; QUEUE_DESC_BYTES], &[2; 16], &mut a),
            S_OK
        );
        assert_eq!(
            create(&DEVICE, std::ptr::null(), std::ptr::null(), &mut b),
            S_OK
        );
        assert!(!a.is_null() && a != b);
        assert_eq!(
            create(
                &DEVICE,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            E_POINTER
        );
        for n in [3, 8, SLOTS - 1] {
            assert_eq!(call(a, n), E_NOTIMPL, "{n}");
        }
        assert_eq!(slot(a, RELEASE), one_reference as *const ());
        // The console's second queue creation gives a queue too.
        // SAFETY: the same signature as slot 8.
        let create_x: extern "win64" fn(
            *const Object,
            *const [u8; QUEUE_DESC_BYTES],
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe {
            std::mem::transmute(slot(
                (&DEVICE as *const Object).cast(),
                CREATE_COMMAND_QUEUE_X,
            ))
        };
        assert_eq!(
            create_x(&DEVICE, std::ptr::null(), std::ptr::null(), &mut b),
            S_OK
        );
        // SAFETY: an object made here.
        assert!(std::ptr::eq(
            unsafe { (*b.cast::<Object>()).vtable },
            &VTABLES[QUEUE_KIND]
        ));
    }

    /// A GPU that only says whether it replays lists.
    #[derive(Debug)]
    pub(super) struct Replays(pub(super) bool);

    impl anaconda_memory::GpuMemory for Replays {
        fn commit(&self, _address: u64, _len: u64) -> Result<(), String> {
            Ok(())
        }

        fn replays_lists(&self) -> bool {
            self.0
        }
    }

    /// A run with `gpu`, and its hatches.
    pub(super) fn run(
        gpu: Option<Replays>,
    ) -> (
        anaconda_native::RunContext,
        std::sync::Arc<anaconda_measure::HatchTally>,
    ) {
        use std::sync::Arc;
        let hatches = Arc::new(anaconda_measure::HatchTally::new());
        let gpu = gpu.map(|gpu| Arc::new(gpu) as Arc<dyn anaconda_memory::GpuMemory>);
        let run = anaconda_native::RunContext::new(0, Arc::clone(&hatches), gpu);
        (run, hatches)
    }

    /// The address of a page that is reserved and not committed, so no
    /// byte of it can be read or written.
    #[cfg(windows)]
    pub(super) fn reserved_page() -> usize {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE, PAGE_NOACCESS};
        const PAGE: usize = 0x1000;
        // SAFETY: a reserve of fresh address space, left reserved.
        let page = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!page.is_null());
        page as usize
    }

    /// Calls so far of method `n` of `kind`.
    pub(super) fn calls(kind: usize, n: usize) -> u32 {
        trace::CALLS[kind][n].load(Ordering::Relaxed)
    }

    #[test]
    fn an_unserved_method_is_counted_and_answers_not_implemented() {
        // A slot no other test calls on this kind, so the count is exact.
        const SLOT: usize = 200;
        let object = Object::new(&VTABLES[QUERY_HEAP_KIND]);
        let this: *const c_void = (&object as *const Object).cast();
        let before = calls(QUERY_HEAP_KIND, SLOT);
        // More calls than are logged in full: each is still counted.
        for n in 1..=trace::LOGGED + 1 {
            assert_eq!(call(this, SLOT), E_NOTIMPL);
            assert_eq!(calls(QUERY_HEAP_KIND, SLOT), before + n);
        }
    }

    #[test]
    fn a_present_like_call_starts_a_frame_and_the_named_frames_are_logged() {
        // No other test calls the present-like method, so this one owns
        // the frame count.
        let first = trace::ORDER_FRAMES[0];
        let seen = |before, frame, ordered| trace::Seen {
            before,
            frame,
            ordered,
        };
        let present = || trace::seen(QUEUE_KIND, trace::PRESENT_LIKE);
        assert_eq!(present(), seen(0, first, true));
        // Another method does not start a frame.
        let other = trace::seen(QUEUE_KIND, trace::PRESENT_LIKE + 1);
        assert_eq!((other.frame, other.ordered), (first, true));
        assert_eq!(present(), seen(1, first + 1, false));
    }

    #[test]
    fn an_unserved_op_of_method_80_stays_a_first_call_after_frame_waits() {
        // What each frame wait does, more often than first calls are logged.
        for _ in 0..=trace::LOGGED {
            trace::mark(DEVICE_KIND, DEVICE_80, 0, &[]);
        }
        // This test and the method 80 test make one unserved op each.
        assert!(other_op().first());
    }

    #[test]
    fn a_wait_is_unmet_only_below_the_waited_value() {
        assert!(unmet(9, 10));
        assert!(!unmet(10, 10));
        assert!(!unmet(11, 10));
    }

    #[test]
    fn a_close_is_counted_and_a_list_is_known_by_its_vtable() {
        let typed = list::List::new(Object::new(&VTABLES[LIST_KIND]));
        let list: *const Object = (&typed as *const list::List).cast();
        let closes = calls(LIST_KIND, CLOSE);
        assert_eq!(close(list), S_OK);
        // Other tests close lists too, so a close only rises. The list
        // module's test counts the reset apart from it.
        assert!(calls(LIST_KIND, CLOSE) > closes);
        // A list is known by its vtable, and nothing else is one.
        assert!(is_kind(list.cast(), LIST_KIND));
        assert!(!is_kind((&DEVICE as *const Object).cast(), LIST_KIND));
        assert!(!is_kind(std::ptr::null(), LIST_KIND));
    }

    #[test]
    fn the_fields_a_list_was_given_are_named_by_offset() {
        assert_eq!(set_fields(&[0, 0]), "none");
        assert_eq!(set_fields(&[0, 0x10, 0, 7]), "+0x10=0x10 +0x20=0x7");
    }

    #[test]
    fn allocators_and_fences_are_made_as_their_own_kinds() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        let (mut allocator, mut fence) = (std::ptr::null(), std::ptr::null());
        // SAFETY: the served slots' signatures.
        let create_allocator: extern "win64" fn(
            *const Object,
            u32,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_COMMAND_ALLOCATOR)) };
        let create_fence: extern "win64" fn(
            *const Object,
            u64,
            u32,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_FENCE)) };
        assert_eq!(create_allocator(&DEVICE, 0, &[3; 16], &mut allocator), S_OK);
        assert_eq!(create_fence(&DEVICE, 0, 1, &[4; 16], &mut fence), S_OK);
        assert_eq!(
            create_fence(&DEVICE, 0, 1, &[4; 16], std::ptr::null_mut()),
            E_POINTER
        );
        // SAFETY: objects made here.
        unsafe {
            assert!(std::ptr::eq(
                (*allocator.cast::<Object>()).vtable,
                &VTABLES[ALLOCATOR_KIND]
            ));
            assert!(std::ptr::eq(
                (*fence.cast::<Object>()).vtable,
                &VTABLES[FENCE_KIND]
            ));
        }
        assert_eq!(call(fence, 9), E_NOTIMPL);
    }

    #[test]
    fn a_fence_completes_when_a_queue_or_the_cpu_signals_it() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        // SAFETY: the served slots' signatures.
        let create_fence: extern "win64" fn(
            *const Object,
            u64,
            u32,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_FENCE)) };
        let create_queue: extern "win64" fn(
            *const Object,
            *const [u8; QUEUE_DESC_BYTES],
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_COMMAND_QUEUE)) };
        let (mut fence, mut queue) = (std::ptr::null(), std::ptr::null());
        assert_eq!(create_fence(&DEVICE, 5, 0, &[4; 16], &mut fence), S_OK);
        assert_eq!(
            create_queue(&DEVICE, std::ptr::null(), std::ptr::null(), &mut queue),
            S_OK
        );
        type Value = extern "win64" fn(*const c_void) -> u64;
        type Address = extern "win64" fn(*const c_void) -> *const u64;
        type Signal = extern "win64" fn(*const c_void, u64) -> u32;
        // SAFETY: the served slots' signatures.
        let completed: Value = unsafe { std::mem::transmute(slot(fence, GET_COMPLETED_VALUE)) };
        let address: Address = unsafe { std::mem::transmute(slot(fence, COMPLETED_VALUE_ADDRESS)) };
        let signal: Signal = unsafe { std::mem::transmute(slot(fence, FENCE_SIGNAL)) };
        let read = || unsafe { *address(fence) };
        assert_eq!((completed(fence), read()), (5, 5));
        assert_eq!(signal(fence, 6), S_OK);
        assert_eq!((completed(fence), read()), (6, 6));
        type OnFence = extern "win64" fn(*const c_void, *const c_void, u64) -> u32;
        type Frequency = extern "win64" fn(*const c_void, *mut u64) -> u32;
        // SAFETY: the served slots' signatures.
        let queue_signal: OnFence = unsafe { std::mem::transmute(slot(queue, QUEUE_SIGNAL)) };
        let queue_wait: OnFence = unsafe { std::mem::transmute(slot(queue, QUEUE_WAIT)) };
        let frequency: Frequency =
            unsafe { std::mem::transmute(slot(queue, GET_TIMESTAMP_FREQUENCY)) };
        assert_eq!(queue_signal(queue, fence, 9), S_OK);
        assert_eq!(read(), 9);
        // No other test makes a queue wait, so the unmet count is exact.
        let unmet = || UNMET_WAITS.load(Ordering::Relaxed);
        let waits = unmet();
        assert_eq!(queue_wait(queue, fence, 10), S_OK);
        assert_eq!(unmet(), waits + 1);
        assert_eq!(queue_wait(queue, fence, 9), S_OK);
        assert_eq!(unmet(), waits + 1);
        // Not a fence: refused, nothing written.
        assert_eq!(queue_signal(queue, queue, 11), E_INVALIDARG);
        assert_eq!(queue_signal(queue, std::ptr::null(), 11), E_INVALIDARG);
        assert_eq!(queue_wait(queue, std::ptr::null(), 11), E_INVALIDARG);
        assert_eq!(read(), 9);
        let mut hz = 0;
        assert_eq!(frequency(queue, &mut hz), S_OK);
        assert_ne!(hz, 0);
        assert_eq!(frequency(queue, std::ptr::null_mut()), E_POINTER);
    }

    #[test]
    fn device_method_80_gives_frame_tokens_and_waits_on_the_frame_clock() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        // SAFETY: the served slot's signature.
        let frame: extern "win64" fn(*const Object, u32, u32, u32, u32, *mut u64) -> u32 =
            unsafe { std::mem::transmute(slot(device, DEVICE_80)) };
        let (mut a, mut b) = (0, 0);
        assert_eq!(frame(&DEVICE, 0, 0, 0, 2, &mut a), S_OK);
        assert_eq!(frame(&DEVICE, 0, 0, 0, 2, &mut b), S_OK);
        assert!(a != 0 && b > a);
        assert_eq!(frame(&DEVICE, 0, 0, 0, 2, std::ptr::null_mut()), E_POINTER);
        assert_eq!(frame(&DEVICE, 9, 0, 0, 0, &mut a), E_NOTIMPL);
        // The wait itself, on the clock's arithmetic.
        let (now, tick) = (Instant::now(), Duration::from_millis(33));
        assert_eq!(frame_deadline(None, now, tick), (now, now + tick));
        // Ahead of the clock: wait for the next tick.
        let next = now + tick;
        assert_eq!(frame_deadline(Some(next), now, tick), (next, next + tick));
        // Behind it: no wait, and no burst to catch up.
        let late = now + 3 * tick;
        assert_eq!(frame_deadline(Some(next), late, tick), (late, late + tick));
        assert_eq!(VTABLES[LIST_KIND].0[LIST_RESET_X], reset as *const ());
    }

    #[test]
    fn the_frame_rate_switch_only_ever_shortens_the_titles_interval() {
        const TITLE: u64 = 33_333;
        // Off: the title's interval, not shortened, so no hatch.
        assert_eq!(shortened_frame_micros(TITLE, 0), None);
        // Faster than the title: 1/N s, shortened.
        assert_eq!(shortened_frame_micros(TITLE, 60), Some(16_666));
        assert_eq!(shortened_frame_micros(TITLE, 31), Some(32_258));
        // The title's own rate, which rounds to its interval: not shortened.
        assert_eq!(shortened_frame_micros(TITLE, 30), None);
        // Slower than the title: never slows it down, not shortened.
        assert_eq!(shortened_frame_micros(TITLE, 1), None);
        assert_eq!(shortened_frame_micros(TITLE, 29), None);
        // Past a million a second, and the largest rate: the floor, not 0.
        let floor = Some(MIN_FRAME_MICROS);
        assert_eq!(shortened_frame_micros(TITLE, MICROS_PER_SECOND), floor);
        assert_eq!(shortened_frame_micros(TITLE, MICROS_PER_SECOND + 1), floor);
        assert_eq!(shortened_frame_micros(TITLE, u64::MAX), floor);
        // An interval already at or below the floor is the title's, kept.
        assert_eq!(shortened_frame_micros(MIN_FRAME_MICROS, u64::MAX), None);
        assert_eq!(shortened_frame_micros(0, u64::MAX), None);
    }

    #[test]
    fn an_object_holds_the_fields_the_title_writes_itself() {
        assert_eq!(std::mem::size_of::<Object>(), OBJECT_BYTES);
        const { assert!(0x544 + 32 <= OBJECT_BYTES) };
    }

    #[test]
    fn pipeline_states_are_made_from_a_description_or_a_stream() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        type FromDesc = extern "win64" fn(
            *const Object,
            *const [u8; PIPELINE_DESC_BYTES],
            usize,
            usize,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32;
        type FromStream = extern "win64" fn(
            *const Object,
            *const [u64; 2],
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32;
        // SAFETY: the served slots' signatures.
        let from_desc: FromDesc =
            unsafe { std::mem::transmute(slot(device, CREATE_PIPELINE_STATE)) };
        let from_stream: FromStream =
            unsafe { std::mem::transmute(slot(device, CREATE_PIPELINE_STATE_STREAM)) };
        let (mut a, mut b) = (std::ptr::null(), std::ptr::null());
        let desc = [0u8; PIPELINE_DESC_BYTES];
        timed_here();
        assert_eq!(from_desc(&DEVICE, &desc, 0, 0, &[6; 16], &mut a), S_OK);
        assert_eq!(timed_here(), [Work::ComputeCreate]);
        let stream = [0u8; 0x2b0];
        let sized = [0x2b0, stream.as_ptr() as u64];
        assert_eq!(from_stream(&DEVICE, &sized, &[6; 16], &mut b), S_OK);
        assert!(!a.is_null() && a != b);
        assert_eq!(timed_here(), [Work::GraphicsCreate]);
        let described = shaders::tests::described_stream(0);
        let mut c = std::ptr::null();
        let sized = [described.len() as u64, described.as_ptr() as u64];
        assert_eq!(from_stream(&DEVICE, &sized, &[6; 16], &mut c), S_OK);
        let (_, number, _) = shaders::of_stream(sized[1], sized[0]);
        assert!(number.is_some());
        for (p, description) in [(a, None), (b, None), (c, number)] {
            assert!(is_kind(p, PIPELINE_KIND));
            // SAFETY: pipelines made here.
            assert_eq!(unsafe { (*p.cast::<Pipeline>()).description }, description);
        }
        let null = std::ptr::null_mut();
        assert_eq!(from_desc(&DEVICE, &desc, 0, 0, &[6; 16], null), E_POINTER);
        assert_eq!(
            from_stream(&DEVICE, std::ptr::null(), &[6; 16], null),
            E_POINTER
        );
    }

    #[test]
    fn custom_heap_properties_are_written_to_the_buffer_before_this() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        // SAFETY: the served slot's signature.
        let get: extern "win64" fn(
            *mut HeapProperties,
            *const c_void,
            u32,
            u32,
        ) -> *mut HeapProperties =
            unsafe { std::mem::transmute(slot(device, GET_CUSTOM_HEAP_PROPERTIES)) };
        let mut props = HeapProperties::default();
        for (heap_type, cpu_page) in [(1, 1), (2, 2), (3, 3)] {
            assert_eq!(get(&mut props, device, 1, heap_type), &mut props as *mut _);
            assert_eq!(
                props,
                HeapProperties {
                    heap_type: 4,
                    cpu_page,
                    memory_pool: 1,
                    creation_nodes: 1,
                    visible_nodes: 1
                }
            );
        }
        // Not a standard heap type: all unknown.
        get(&mut props, device, 1, 4);
        assert_eq!(props, HeapProperties::default());
        // No buffer: nothing written, null back.
        assert!(get(std::ptr::null_mut(), device, 1, 1).is_null());
    }

    #[test]
    fn a_command_list_is_made_and_closes() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        // SAFETY: the served slot's signature.
        let create: extern "win64" fn(
            *const Object,
            *const [u8; LIST_DESC_BYTES],
            *const c_void,
            *const c_void,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_COMMAND_LIST_X)) };
        let mut list = std::ptr::null();
        let desc = [0u8; LIST_DESC_BYTES];
        let null = std::ptr::null();
        assert_eq!(
            create(&DEVICE, &desc, null, null, &[5; 16], &mut list),
            S_OK
        );
        // SAFETY: an object made here.
        assert!(std::ptr::eq(
            unsafe { (*list.cast::<Object>()).vtable },
            &VTABLES[LIST_KIND]
        ));
        assert_eq!(
            create(
                &DEVICE,
                std::ptr::null(),
                null,
                null,
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            E_POINTER
        );
        assert_eq!(call(list, CLOSE), S_OK);
        assert_eq!(call(list, 131), E_NOTIMPL);
    }

    #[test]
    fn frame_pacing_calls_are_taken() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        for n in [SET_FRAME_INTERVAL, SCHEDULE_FRAME_EVENT] {
            // SAFETY: both take `this` and four values, the last on the
            // stack.
            let f: extern "win64" fn(*const Object, usize, u32, usize, u32) -> u32 =
                unsafe { std::mem::transmute(slot(device, n)) };
            assert_eq!(f(&DEVICE, 0, 33_333, 3, 0), S_OK, "{n}");
        }
    }

    #[test]
    fn a_resource_at_an_address_answers_that_address() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        // SAFETY: the served slot's signature.
        let create: extern "win64" fn(
            *const Object,
            u64,
            *const [u8; RESOURCE_DESC_BYTES],
            u32,
            *const c_void,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_RESOURCE_AT_ADDRESS)) };
        let null = std::ptr::null();
        let mut r = null;
        let desc = [0u8; RESOURCE_DESC_BYTES];
        assert_eq!(
            create(&DEVICE, 0x0001_2f2f_0000, &desc, !0, null, &[0; 16], &mut r),
            S_OK
        );
        assert_eq!(
            create(&DEVICE, 1, &desc, 0, null, &[0; 16], std::ptr::null_mut()),
            E_POINTER
        );
        let r: *const Object = r.cast();
        assert_eq!(get_gpu_virtual_address(r), 0x0001_2f2f_0000);
        let mut data = 0;
        assert_eq!(map(r, 0, null, &mut data), S_OK);
        assert_eq!(data, 0x0001_2f2f_0000);
        assert_eq!(map(r, 0, null, std::ptr::null_mut()), S_OK);
        unmap(r, 0, null);
        assert_eq!(call(r.cast(), 12), E_NOTIMPL);
    }

    #[test]
    fn a_map_range_names_all_for_null_and_nothing_when_empty() {
        let whole = 0x1000;
        assert_eq!(range_named(std::ptr::null(), whole), Some((0, whole)));
        let part = [0x10u64, 0x30];
        assert_eq!(range_named(part.as_ptr().cast(), whole), Some((0x10, 0x20)));
        for empty in [[0u64, 0], [0x30, 0x10]] {
            assert_eq!(range_named(empty.as_ptr().cast(), whole), None);
        }
    }

    #[test]
    fn a_map_range_is_cut_to_the_resource() {
        let whole = 0x1000;
        let over = [0x10u64, u64::MAX];
        assert_eq!(
            range_named(over.as_ptr().cast(), whole),
            Some((0x10, 0xff0))
        );
        let past = [0x2000u64, 0x3000];
        assert_eq!(range_named(past.as_ptr().cast(), whole), None);
        // A size not known names the range's first byte only.
        assert_eq!(range_named(over.as_ptr().cast(), 0), Some((0x10, 0)));
        assert_eq!(range_named(past.as_ptr().cast(), 0), Some((0x2000, 0)));
    }

    #[test]
    fn an_unmap_naming_more_than_the_resource_returns() {
        let r = committed_texture();
        let untracked = || run_sections().line(None).untracked();
        let before = untracked();
        // Walked section by section uncut, this would not end.
        let written = [0u64, u64::MAX];
        unmap(r, 0, written.as_ptr().cast());
        // Other tests add untracked sections too, but none near 2^43.
        assert!(untracked() - before < 1 << 20);
    }

    #[test]
    fn a_map_counts_the_first_map_by_dimension_and_reads_of_gpu_written() {
        let r = committed_texture();
        let line = || run_sections().line(None);
        let reads = || line().accesses(anaconda_memory::sections::Access::CpuReadOfGpuWritten);
        let textures_2d = || line().mapped(3);
        let address = view::host_resource(r as u64).unwrap().address;
        run_sections().access(address, 0, anaconda_memory::sections::Access::GpuWrite);
        let (maps, read) = (textures_2d(), reads());
        let mut data = 0u64;
        assert_eq!(map(r, 0, std::ptr::null(), &mut data), S_OK);
        assert_eq!(data, address);
        // Other tests map too, so only a rise is certain.
        assert!(textures_2d() > maps);
        assert!(reads() > read);
    }

    #[test]
    fn an_unmap_naming_written_bytes_counts_a_cpu_write() {
        let r = committed_texture();
        let writes = || {
            run_sections()
                .line(None)
                .accesses(anaconda_memory::sections::Access::CpuWrite)
        };
        let before = writes();
        let written = [0u64, 0x10];
        unmap(r, 0, written.as_ptr().cast());
        // Other tests unmap too, so only a rise is certain.
        assert!(writes() > before);
    }

    /// The bytes of [`texture_256`]'s footprint.
    const TEXTURE_256_BYTES: u64 = 0x4_0000;

    /// A 256 x 256 RGBA8 texture of one mip.
    fn texture_256() -> [u8; RESOURCE_DESC_BYTES] {
        let mut desc = [0u8; RESOURCE_DESC_BYTES];
        desc[0] = 3;
        desc[16..24].copy_from_slice(&256u64.to_le_bytes());
        desc[24..28].copy_from_slice(&256u32.to_le_bytes());
        desc[28] = 1;
        desc[30] = 1;
        desc[32] = 28;
        desc[36] = 1;
        desc
    }

    /// A new committed [`texture_256`].
    fn committed_texture() -> *const Object {
        let mut r = std::ptr::null();
        assert_eq!(committed(0, &texture_256(), 0, &[0; 16], &mut r), S_OK);
        r.cast()
    }

    /// A GPU that keeps what is released to it, as one whose work still
    /// runs does.
    #[derive(Debug, Default)]
    struct Keeps(Mutex<Vec<anaconda_memory::Released>>);

    impl anaconda_memory::GpuMemory for Keeps {
        fn commit(&self, _address: u64, _len: u64) -> Result<(), String> {
            Ok(())
        }

        fn resource_released(&self, released: anaconda_memory::Released) {
            self.0.lock().unwrap().push(released);
        }
    }

    #[test]
    fn a_committed_resource_counts_references_and_goes_at_the_last_release() {
        let this = committed_texture();
        let word = this as u64;
        assert!(view::host_resource(word).is_some());
        assert_eq!(resource_add_ref(this), 2);
        assert_eq!(release_in(None, this), 1);
        assert!(view::host_resource(word).is_some(), "one reference left");
        let before = resource_counts();
        assert_eq!(release_in(None, this), 0);
        assert!(view::host_resource(word).is_none(), "released for good");
        // Other tests free at the same time: at least.
        assert!(resource_counts().freed >= before.freed + TEXTURE_256_BYTES);
    }

    #[test]
    fn a_released_buffer_is_forgotten_as_a_write_target() {
        // A 256-byte buffer.
        let mut desc = [0u8; RESOURCE_DESC_BYTES];
        (desc[0], desc[17]) = (1, 1);
        let mut r = std::ptr::null();
        assert_eq!(committed(0, &desc, 0, &[0; 16], &mut r), S_OK);
        let this: *const Object = r.cast();
        let resource = live_resource(this as u64).unwrap();
        let (address, width) = (resource.address, resource.width());
        assert_eq!(width, 0x100);
        resource.mark_gpu_written(WrittenBy::Barrier);
        resource.note_mesh_arguments();
        drop(resource);
        let overlaps = || write_targets().overlaps(address, width);
        assert!(overlaps().gpu_written && overlaps().mesh_arguments);
        assert_eq!(release_in(None, this), 0);
        assert_eq!(
            overlaps(),
            anaconda_memory::list::table::Overlaps::default(),
            "a buffer made at its address starts unmarked"
        );
    }

    #[test]
    fn every_object_kept_for_the_run_is_counted_by_kind() {
        let kept = || {
            objects_kept()
                .into_iter()
                .find(|&(kind, _, _)| kind == KINDS[QUERY_HEAP_KIND])
                .map_or((0, 0), |(_, count, bytes)| (count, bytes))
        };
        let before = kept();
        let mut out = std::ptr::null();
        assert_eq!(
            made(QUERY_HEAP_KIND, &[0; 16], String::new(), &mut out),
            S_OK
        );
        let after = kept();
        // Other tests make objects at the same time: at least.
        assert!(after.0 > before.0, "{after:?}");
        assert!(after.1 >= before.1 + OBJECT_BYTES as u64, "{after:?}");
    }

    #[test]
    fn a_word_that_names_no_live_resource_is_refused_unread() {
        // Low addresses are never mapped: a read there would fault.
        for word in [0, 8, 0x1000] {
            assert!(view::host_resource(word).is_none());
            let this = word as *const Object;
            assert_eq!(resource_add_ref(this), 0);
            assert_eq!(release_in(None, this), 0);
            assert_eq!(get_gpu_virtual_address(this), 0);
            let mut data = 7;
            assert_eq!(map(this, 0, std::ptr::null(), &mut data), E_INVALIDARG);
            assert_eq!(data, 7);
        }
    }

    #[test]
    fn a_host_handle_keeps_a_released_resource_s_memory() {
        let this = committed_texture();
        let held = live_resource(this as u64).unwrap();
        assert_eq!(release_in(None, this), 0);
        assert!(view::host_resource(this as u64).is_none());
        assert!(resource_counts().waiting >= TEXTURE_256_BYTES);
        // SAFETY: `held` keeps the record, and the record its memory.
        let last = unsafe { *((held.address + TEXTURE_256_BYTES - 1) as *const u8) };
        assert_eq!(last, 0);
        drop(held);
    }

    #[test]
    fn a_released_resource_goes_to_the_gpu_which_frees_it_when_done() {
        let gpu = std::sync::Arc::new(Keeps::default());
        let hatches = std::sync::Arc::new(anaconda_measure::HatchTally::new());
        let run = RunContext::new(0, hatches, Some(gpu.clone()));
        let this = committed_texture();
        let address = get_gpu_virtual_address(this);
        assert_eq!(release_in(Some(&run), this), 0);
        assert!(view::host_resource(this as u64).is_none());
        let kept = std::mem::take(&mut *gpu.0.lock().unwrap());
        assert_eq!(kept.len(), 1);
        assert_eq!(
            (kept[0].resource, kept[0].address, kept[0].bytes),
            (this as u64, address, TEXTURE_256_BYTES)
        );
        assert!(resource_counts().waiting >= TEXTURE_256_BYTES);
        let before = resource_counts();
        drop(kept);
        assert!(resource_counts().freed >= before.freed + TEXTURE_256_BYTES);
    }

    #[test]
    fn a_resource_over_title_memory_is_kept_past_its_last_release_and_counted_once() {
        let (run, hatches) = run(None);
        let at = [0u8; 16].as_ptr() as u64;
        let this: *const Object =
            Resource::register(Resource::new(at, texture_256(), true, None)).cast();
        assert_eq!(release_in(Some(&run), this), 0);
        assert_eq!(view::host_resource(this as u64).unwrap().address, at);
        assert_eq!(hatches.get(Hatch::ResourceKeptPastRelease), 1);
        // A release past the last is refused, not a count below 0.
        assert_eq!(release_in(Some(&run), this), 0);
        assert_eq!(resource_add_ref(this), 1);
        assert_eq!(release_in(Some(&run), this), 0);
        assert_eq!(hatches.get(Hatch::ResourceKeptPastRelease), 1);
        assert!(view::host_resource(this as u64).is_some());
    }

    #[test]
    fn a_committed_resource_gets_zeroed_memory_of_its_footprint() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        // SAFETY: the served slots' signatures.
        let create: extern "win64" fn(
            *const Object,
            *const c_void,
            u32,
            *const [u8; RESOURCE_DESC_BYTES],
            u32,
            *const c_void,
            *const c_void,
            u32,
            *const c_void,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_COMMITTED_RESOURCE)) };
        let info: extern "win64" fn(
            *mut [u64; 2],
            *const Object,
            u32,
            u32,
            *const [u8; RESOURCE_DESC_BYTES],
        ) -> *mut [u64; 2] =
            unsafe { std::mem::transmute(slot(device, GET_RESOURCE_ALLOCATION_INFO)) };
        // A 256 x 256 RGBA8 texture, one mip: 256 KiB at 64 KiB.
        let mut desc = [0u8; RESOURCE_DESC_BYTES];
        desc[0] = 3;
        desc[16..24].copy_from_slice(&256u64.to_le_bytes());
        desc[24..28].copy_from_slice(&256u32.to_le_bytes());
        desc[28] = 1;
        desc[30] = 1;
        desc[32] = 28;
        desc[36] = 1;
        let mut got = [0u64; 2];
        assert_eq!(info(&mut got, &DEVICE, 1, 1, &desc), &mut got as *mut _);
        assert_eq!(got, [0x4_0000, 0x1_0000]);
        // Two laid end to end.
        let two = [desc, desc];
        info(&mut got, &DEVICE, 1, 2, two.as_ptr());
        assert_eq!(got, [0x8_0000, 0x1_0000]);
        // SAFETY: slot 108's signature.
        let info1: extern "win64" fn(
            *mut [u64; 2],
            *const Object,
            u32,
            u32,
            *const [u8; RESOURCE_DESC_BYTES],
            *mut [u64; 3],
        ) -> *mut [u64; 2] =
            unsafe { std::mem::transmute(slot(device, GET_RESOURCE_ALLOCATION_INFO1)) };
        let mut each = [[0u64; 3]; 2];
        info1(&mut got, &DEVICE, 1, 2, two.as_ptr(), each.as_mut_ptr());
        assert_eq!(got, [0x8_0000, 0x1_0000]);
        assert_eq!(
            each,
            [[0, 0x1_0000, 0x4_0000], [0x4_0000, 0x1_0000, 0x4_0000]]
        );
        info1(&mut got, &DEVICE, 1, 1, &desc, std::ptr::null_mut());
        assert_eq!(got, [0x4_0000, 0x1_0000]);

        let null = std::ptr::null();
        let mut r = null;
        let before = resource_counts();
        assert_eq!(
            create(&DEVICE, null, 8, &desc, 0, null, null, 0, null, &[0; 16], &mut r),
            S_OK
        );
        // Other tests make resources at the same time: differences, at least.
        assert!(resource_counts().made >= before.made + 0x4_0000);
        let address = get_gpu_virtual_address(r.cast());
        assert_eq!(address % 0x1_0000, 0);
        // SAFETY: slot 10's signature.
        let get_desc: extern "win64" fn(
            *const c_void,
            *mut [u8; RESOURCE_DESC_BYTES],
        ) -> *mut [u8; RESOURCE_DESC_BYTES] =
            unsafe { std::mem::transmute(slot(r, GET_RESOURCE_DESC)) };
        let mut back = [0u8; RESOURCE_DESC_BYTES];
        assert_eq!(get_desc(r, &mut back), &mut back as *mut _);
        assert_eq!(back, desc);
        assert!(get_desc(r, std::ptr::null_mut()).is_null());
        // SAFETY: the resource's memory, 256 KiB.
        unsafe {
            assert_eq!(*((address + 0x3_fff8) as *const u64), 0);
            *((address + 0x3_fff8) as *mut u64) = 1;
        }
        assert_eq!(
            create(
                &DEVICE,
                null,
                8,
                std::ptr::null(),
                0,
                null,
                null,
                0,
                null,
                &[0; 16],
                &mut r
            ),
            E_INVALIDARG
        );
        assert_eq!(
            create(
                &DEVICE,
                null,
                8,
                &desc,
                0,
                null,
                null,
                0,
                null,
                &[0; 16],
                std::ptr::null_mut()
            ),
            E_POINTER
        );
    }

    #[test]
    fn root_signatures_query_heaps_command_signatures_and_page_ranges_are_taken() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        let null = std::ptr::null();
        let mut out = null;
        // SAFETY: the served slots' signatures.
        let root: extern "win64" fn(
            *const Object,
            u32,
            *const c_void,
            usize,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_ROOT_SIGNATURE)) };
        assert_eq!(root(&DEVICE, 1, null, 64, &[0; 16], &mut out), S_OK);
        assert!(!out.is_null());
        // A bare version 1.0 part with no parameters and no samplers.
        let part: Vec<u8> = [1u32, 0, 24, 0, 24, 0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert_eq!(
            root(
                &DEVICE,
                1,
                part.as_ptr().cast(),
                part.len(),
                &[0; 16],
                &mut out
            ),
            S_OK
        );
        // The object keeps its layout, for a logged dispatch's line.
        assert_eq!(
            root_layout_of(out as u64).map(|l| l.to_string()),
            Some("root signature 1.0 flags 0x0, 0 parameters: 0 static samplers:".into())
        );
        assert_eq!(root_layout_of(device as u64), None, "not a root signature");
        assert_eq!(
            root_layout(part.as_ptr() as u64, part.len() as u64).map(|l| l.to_string()),
            Ok("root signature 1.0 flags 0x0, 0 parameters: 0 static samplers:".into())
        );
        assert_eq!(
            root_layout(part.as_ptr() as u64, 4),
            Err("layout not read: root signature header at byte 0 runs past the end".into())
        );
        assert_eq!(
            root_layout(0, 64),
            Err("layout not read: the bytes are not readable".into())
        );
        let query: extern "win64" fn(
            *const Object,
            *const [u32; 3],
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_QUERY_HEAP)) };
        assert_eq!(query(&DEVICE, &[1, 8, 1], &[0; 16], &mut out), S_OK);
        // The heap keeps its description, for the list's query calls.
        // SAFETY: a query heap just made, alive for the process.
        assert_eq!(unsafe { &*out.cast::<QueryHeap>() }.desc, Some([1, 8, 1]));
        let command: extern "win64" fn(
            *const Object,
            *const [u8; 16],
            *const c_void,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_COMMAND_SIGNATURE)) };
        assert_eq!(command(&DEVICE, &[0; 16], null, &[0; 16], &mut out), S_OK);
        assert_eq!(
            command(&DEVICE, &[0; 16], null, &[0; 16], std::ptr::null_mut()),
            E_POINTER
        );
        let range: extern "win64" fn(*const Object, u64, u64, *mut c_void) -> u32 =
            unsafe { std::mem::transmute(slot(device, REGISTER_PAGE_RANGE)) };
        assert_eq!(
            range(&DEVICE, 0x70_0000_0000, 8, std::ptr::null_mut()),
            S_OK
        );
        // A registration that makes no range is still taken, not kept.
        assert_eq!(
            range(&DEVICE, 0x70_0000_1000, 8, std::ptr::null_mut()),
            S_OK
        );
        assert!(registration_line(0, 8).starts_with("not kept: "));
    }

    #[test]
    fn a_command_signature_keeps_its_argument_types() {
        // Two arguments: a constant (5) and a dispatch (2), each 16 bytes.
        let mut records = [0u8; 2 * ARGUMENT_DESC_BYTES];
        records[0] = 5;
        records[ARGUMENT_DESC_BYTES] = 2;
        let head = |count: u32, at: u64| {
            let mut desc = [0u8; COMMAND_SIGNATURE_DESC_BYTES];
            desc[..4].copy_from_slice(&16u32.to_le_bytes());
            desc[ARGUMENT_COUNT_AT..ARGUMENTS_AT].copy_from_slice(&count.to_le_bytes());
            desc[ARGUMENTS_AT..].copy_from_slice(&at.to_le_bytes());
            desc
        };
        let at = records.as_ptr() as u64;
        assert_eq!(argument_types(head(2, at)), Some(vec![5, 2]));
        assert_eq!(argument_types(head(1, at)), Some(vec![5]));
        assert_eq!(argument_types(head(0, at)), None, "no arguments");
        let past = ARGUMENTS_MAX + 1;
        assert_eq!(argument_types(head(past, at)), None, "past the cap");
        assert_eq!(argument_types(head(1, 0)), None, "unreadable");
        // The created object keeps them.
        let mut out = std::ptr::null();
        let desc = head(2, at);
        let made = create_command_signature(&DEVICE, &desc, std::ptr::null(), &[0; 16], &mut out);
        assert_eq!(made, S_OK);
        assert!(is_kind(out, COMMAND_SIGNATURE_KIND));
        // SAFETY: a command signature just made, alive for the process.
        let signature = unsafe { &*out.cast::<CommandSignature>() };
        assert_eq!(signature.arguments, Some(vec![5, 2]));
    }

    use anaconda_texture::PACKED_TILE;

    /// Slot 10's signature.
    type TilingQuery =
        extern "win64" fn(*const c_void, *mut u32, *mut u8, *mut u8, *mut u32, u32, *mut u8) -> u32;

    /// Little-endian dwords.
    fn dwords(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn the_texture_computer_gives_a_texel_s_offset_in_the_packed_rows() {
        // 128 x 64 R8G8B8A8 (28), 2 mips, 3 array slices: a slice's mip 0
        // is 128 x 64 x 4 bytes, mip 1 64 x 32 x 4.
        let mut desc = [0u8; DESCRIPTION_BYTES];
        (desc[0], desc[16], desc[24], desc[28], desc[30], desc[32]) = (3, 128, 64, 3, 2, 28);
        let mut computer = std::ptr::null();
        assert_eq!(xg_create_texture_computer(&desc, &mut computer), S_OK);
        // SAFETY: slot 6's signature.
        let offset: extern "win64" fn(*const c_void, u64, u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(slot(computer, TEXEL_OFFSET)) };
        assert_eq!(offset(computer, 0, 0, 0, 0, 0), 0);
        assert_eq!(offset(computer, 0, 0, 5, 2, 0), (2 * 128 + 5) * 4);
        let slice = (128 * 64 + 64 * 32) * 4;
        assert_eq!(
            offset(computer, 0, 1, 1, 1, 2),
            2 * slice + 128 * 64 * 4 + (64 + 1) * 4
        );
        assert_eq!(offset(computer, 0, 2, 0, 0, 0), 0, "no mip 2");
        // Upper halves left in the registers are not part of the values.
        let junk = 1 << 32;
        assert_eq!(
            offset(computer, junk, junk | 1, junk | 1, junk | 1, junk | 2),
            2 * slice + 128 * 64 * 4 + (64 + 1) * 4
        );
    }

    #[test]
    fn the_texture_computer_answers_its_layout_in_the_packed_rows() {
        // 128 x 64 R8G8B8A8 (28), 2 mips, 3 array slices, as above.
        let mut desc = [0u8; DESCRIPTION_BYTES];
        (desc[0], desc[16], desc[24], desc[28], desc[30], desc[32]) = (3, 128, 64, 3, 2, 28);
        let mut computer = std::ptr::null();
        assert_eq!(xg_create_texture_computer(&desc, &mut computer), S_OK);
        // SAFETY: slot 2's signature.
        let layout: extern "win64" fn(*const c_void, *mut u8) -> u32 =
            unsafe { std::mem::transmute(slot(computer, RESOURCE_LAYOUT)) };
        let mut buffer = vec![0xccu8; 0x1b40];
        assert_eq!(layout(computer, buffer.as_mut_ptr()), S_OK);
        let q = |at: usize| u64::from_le_bytes(buffer[at..at + 8].try_into().unwrap());
        let d = |at: usize| u32::from_le_bytes(buffer[at..at + 4].try_into().unwrap());
        let (mip0, mip1) = (128 * 64 * 4, 64 * 32 * 4);
        assert_eq!(q(0x18 + 0x10), mip0 + mip1, "bytes between array slices");
        let (e0, e1) = (0x50, 0x50 + 0x70);
        assert_eq!(
            (q(e0), q(e0 + 8), q(e0 + 0x10), d(e0 + 0x1c)),
            (mip0, 0, mip0, 512)
        );
        assert_eq!(
            (q(e1), q(e1 + 8), q(e1 + 0x10), d(e1 + 0x1c)),
            (mip1, mip0, mip1, 256)
        );
        assert!(
            buffer[e1 + 0x70..0x1b38].iter().all(|&b| b == 0),
            "the rest is zero"
        );
        assert!(
            buffer[0x1b38..].iter().all(|&b| b == 0xcc),
            "nothing past the layout"
        );
        assert_eq!(layout(computer, std::ptr::null_mut()), E_POINTER);
    }

    #[test]
    fn the_texture_computer_answers_a_64k_tiled_texture_s_tiles() {
        // 1024 x 1024 BC7 (98), full chain, layout 0x10a, as run 47 showed.
        let mut desc = [0u8; DESCRIPTION_BYTES];
        (desc[0], desc[17], desc[25], desc[28], desc[32]) = (3, 4, 4, 1, 98);
        desc[44..48].copy_from_slice(&0x10au32.to_le_bytes());
        let mut computer = std::ptr::null();
        assert_eq!(xg_create_texture_computer(&desc, &mut computer), S_OK);
        // SAFETY: slot 10's signature.
        let query: TilingQuery =
            unsafe { std::mem::transmute(slot(computer, GET_RESOURCE_TILING)) };
        let (mut count, mut packed, mut shape) = (7u32, [0xeeu8; 16], [0xeeu8; 16]);
        let (mut asked, mut tilings) = (16u32, [0xeeu8; 16 * SUBRESOURCE_TILING_BYTES]);
        let (p, t) = (packed.as_mut_ptr(), shape.as_mut_ptr());
        assert_eq!(
            query(
                computer,
                &mut count,
                p,
                t,
                &mut asked,
                0,
                tilings.as_mut_ptr()
            ),
            S_OK
        );
        // Mips 0 to 2 have 4 x 4, 2 x 2 and 1 x 1 tiles; 8 mips share the
        // tail in tile 0; mip 0's tiles are the last.
        assert_eq!(count, 22);
        assert_eq!(
            (packed[0], packed[1], dwords(&packed[4..12])),
            (3, 8, vec![1, 0])
        );
        assert_eq!(dwords(&shape[..12]), [256, 256, 1]);
        assert_eq!(asked, 11);
        let mip = |t: &[u8], i: usize| {
            dwords(&t[i * SUBRESOURCE_TILING_BYTES..(i + 1) * SUBRESOURCE_TILING_BYTES])
        };
        assert_eq!(mip(&tilings, 0), [4, 4 | 1 << 16, 6]);
        assert_eq!(mip(&tilings, 2), [1, 1 | 1 << 16, 1]);
        assert_eq!(mip(&tilings, 3), [0, 0, PACKED_TILE]);
        assert!(tilings[11 * SUBRESOURCE_TILING_BYTES..]
            .iter()
            .all(|&b| b == 0xee));
        // From mip 9, at most 5 asked: 2 written. From past the end: none.
        let (mut asked, mut few) = (5u32, [0xeeu8; 3 * SUBRESOURCE_TILING_BYTES]);
        assert_eq!(
            query(computer, &mut count, p, t, &mut asked, 9, few.as_mut_ptr()),
            S_OK
        );
        assert_eq!((asked, mip(&few, 1)), (2, vec![0, 0, PACKED_TILE]));
        assert!(few[2 * SUBRESOURCE_TILING_BYTES..]
            .iter()
            .all(|&b| b == 0xee));
        asked = 5;
        assert_eq!(
            query(computer, &mut count, p, t, &mut asked, 11, few.as_mut_ptr()),
            S_OK
        );
        assert_eq!(asked, 0);
        // Null out-pointers are skipped.
        let none: *mut u8 = std::ptr::null_mut();
        assert_eq!(
            query(computer, none.cast(), none, none, none.cast(), 0, none),
            S_OK
        );

        // Another mode: nothing but zero counts.
        desc[44] = 5;
        let mut other = std::ptr::null();
        assert_eq!(xg_create_texture_computer(&desc, &mut other), S_OK);
        let (mut count, mut asked) = (7u32, 16u32);
        let (mut packed, mut shape, mut tilings) = ([0xeeu8; 16], [0xeeu8; 16], [0xeeu8; 12]);
        let (p, t, l) = (
            packed.as_mut_ptr(),
            shape.as_mut_ptr(),
            tilings.as_mut_ptr(),
        );
        assert_eq!(query(other, &mut count, p, t, &mut asked, 0, l), S_OK);
        assert_eq!((count, asked), (0, 0));
        assert!(packed
            .iter()
            .chain(&shape)
            .chain(&tilings)
            .all(|&b| b == 0xee));
    }

    #[test]
    fn the_pc_committed_resource_and_the_texture_computer_are_served() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        let null = std::ptr::null();
        // SAFETY: the served slot's signature.
        let create: extern "win64" fn(
            *const Object,
            *const c_void,
            u32,
            *const [u8; RESOURCE_DESC_BYTES],
            u32,
            *const c_void,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_COMMITTED_RESOURCE_PC)) };
        // A 256-byte readback buffer (run 37).
        let mut desc = [0u8; RESOURCE_DESC_BYTES];
        desc[0] = 1;
        desc[16] = 0;
        desc[17] = 1;
        let mut r = null;
        assert_eq!(
            create(&DEVICE, null, 0, &desc, 0x400, null, &[0; 16], &mut r),
            S_OK
        );
        assert_ne!(get_gpu_virtual_address(r.cast()), 0);
        assert_eq!(
            create(
                &DEVICE,
                null,
                0,
                std::ptr::null(),
                0,
                null,
                &[0; 16],
                &mut r
            ),
            E_INVALIDARG
        );

        // A 2 x 2 R8 (61) texture with two mips, in the rows mode (0x100).
        let mut desc = [0u8; DESCRIPTION_BYTES];
        (desc[0], desc[16], desc[24], desc[30], desc[32]) = (3, 2, 2, 2, 61);
        desc[44..48].copy_from_slice(&0x100u32.to_le_bytes());
        let mut computer = null;
        assert_eq!(xg_create_texture_computer(&desc, &mut computer), S_OK);
        assert!(xg_create_texture_computer(&desc, std::ptr::null_mut()) == E_POINTER);
        // SAFETY: slot 8's signature.
        let copy: extern "win64" fn(*const c_void, *mut u8, u32, u32, *const u8, u64, u64) -> u32 =
            unsafe { std::mem::transmute(slot(computer, COPY_INTO_SUBRESOURCE)) };
        // Mip 0's rows are 3 apart in the source; mip 1 is the fifth byte.
        let (source, mut resource) = ([1u8, 2, 0xee, 3, 4], [0u8; 6]);
        let to = resource.as_mut_ptr();
        // The pitches' stack slots keep a stale high half (run 44).
        let stale = 1 << 32;
        assert_eq!(
            copy(computer, to, 0, 0, source.as_ptr(), stale | 3, stale),
            S_OK
        );
        assert_eq!(copy(computer, to, 0, 1, [5u8].as_ptr(), 1, 0), S_OK);
        assert_eq!(resource, [1, 2, 3, 4, 5, 0]);
        let wrong = [9u8; 5];
        // Not done, and nothing written: a subresource it does not have, a
        // second plane, a row pitch below a row, no destination.
        assert_eq!(copy(computer, to, 0, 2, wrong.as_ptr(), 3, 0), S_OK);
        assert_eq!(copy(computer, to, 1, 0, wrong.as_ptr(), 3, 0), S_OK);
        assert_eq!(copy(computer, to, 0, 0, wrong.as_ptr(), 1, 0), S_OK);
        assert_eq!(
            copy(computer, std::ptr::null_mut(), 0, 0, wrong.as_ptr(), 3, 0),
            S_OK
        );
        assert_eq!(copy(computer, to, 0, 0, std::ptr::null(), 3, 0), E_POINTER);
        // Nor a texture past the largest slice: 2^63 R8 texels in a row.
        let mut huge = desc;
        (huge[16], huge[23], huge[24], huge[30]) = (0, 0x80, 1, 1);
        let mut longest = null;
        assert_eq!(xg_create_texture_computer(&huge, &mut longest), S_OK);
        assert_eq!(copy(longest, to, 0, 0, wrong.as_ptr(), 1 << 63, 0), S_OK);
        // Nor in the 64 KiB tiled mode, or a format with no size.
        for (at, value) in [(44, TILES_64K_MODE), (32, 0)] {
            let mut other = desc;
            other[at] = value;
            let mut tiled = null;
            assert_eq!(xg_create_texture_computer(&other, &mut tiled), S_OK);
            assert_eq!(copy(tiled, to, 0, 0, wrong.as_ptr(), 3, 0), S_OK);
        }
        assert_eq!(resource, [1, 2, 3, 4, 5, 0]);
        // The swizzled modes are copied as rows, the layout `footprint`
        // sized the resource in (run 53: 64 x 64 arrays in mode 5).
        for swizzled in [2, 5] {
            let mut other = desc;
            other[44] = swizzled;
            let mut computer = null;
            assert_eq!(xg_create_texture_computer(&other, &mut computer), S_OK);
            let mut resource = [0u8; 6];
            let to = resource.as_mut_ptr();
            assert_eq!(copy(computer, to, 0, 0, source.as_ptr(), 3, 0), S_OK);
            assert_eq!(copy(computer, to, 0, 1, [5u8].as_ptr(), 1, 0), S_OK);
            assert_eq!(resource, [1, 2, 3, 4, 5, 0]);
        }
        let mut mode = 7u32;
        assert_eq!(xg_suggest_swizzle_mode(0, 0, &mut mode), S_OK);
        assert_eq!(mode, 0);
        assert_eq!(xg_suggest_swizzle_mode(0, 0, std::ptr::null_mut()), S_OK);
    }

    #[test]
    fn a_descriptor_heap_answers_its_start_in_rax_and_uses_title_memory() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        // SAFETY: the served slot's signature.
        let create: extern "win64" fn(
            *const Object,
            *const HeapDesc,
            *const [u8; 16],
            *mut *const c_void,
        ) -> u32 = unsafe { std::mem::transmute(slot(device, CREATE_DESCRIPTOR_HEAP)) };
        // SAFETY: the served slots' signature: the heap alone, the handle in rax.
        let start = |heap: *const c_void, method| -> u64 {
            let f: extern "win64" fn(*const c_void) -> u64 =
                unsafe { std::mem::transmute(slot(heap, method)) };
            f(heap)
        };
        let mut heap = std::ptr::null();
        let desc = HeapDesc {
            desc: [0, 64, 1, 1],
            address: 0,
            bytes: 0,
        };
        assert_eq!(create(&DEVICE, &desc, &[0; 16], &mut heap), S_OK);
        assert_eq!(
            create(&DEVICE, std::ptr::null(), &[0; 16], &mut heap),
            E_POINTER
        );
        let cpu = start(heap, GET_CPU_START);
        assert!(cpu != 0 && cpu == start(heap, GET_GPU_START));
        // No title memory: 64 descriptors of 32 bytes, zeroed and writable.
        // SAFETY: the heap's memory.
        unsafe {
            assert_eq!(*((cpu + 63 * 32) as *const u64), 0);
            *((cpu + 63 * 32) as *mut u64) = 5;
        }
        let mut got = [0u32; 4];
        heap_desc((&mut got as *mut [u32; 4]).cast(), heap.cast_mut());
        assert_eq!(got, desc.desc);

        // The title's own memory: the heap starts there (the title checks).
        let memory = vec![0u64; 64 * 4];
        let given = HeapDesc {
            address: memory.as_ptr() as u64,
            bytes: 64 * 32,
            ..desc
        };
        assert_eq!(create(&DEVICE, &given, &[0; 16], &mut heap), S_OK);
        assert_eq!(start(heap, GET_CPU_START), given.address);
        assert_eq!(start(heap, GET_GPU_START), given.address);

        // Leftover bytes after a PC-sized description (run 35): host memory.
        let stray = HeapDesc {
            address: 0xffff_ffff_ffff_0000,
            bytes: 0x461e_0401,
            ..desc
        };
        assert_eq!(create(&DEVICE, &stray, &[0; 16], &mut heap), S_OK);
        let host = start(heap, GET_CPU_START);
        assert_ne!(host, stray.address);
        // SAFETY: the heap's host memory, 64 descriptors of 32 bytes.
        unsafe { *((host + 63 * 32) as *mut u64) = 1 };
    }

    #[test]
    fn descriptor_sizes_are_the_console_gpu_s() {
        let device: *const c_void = (&DEVICE as *const Object).cast();
        // SAFETY: the served slot's signature.
        let size: extern "win64" fn(*const Object, u32) -> u32 =
            unsafe { std::mem::transmute(slot(device, GET_DESCRIPTOR_HANDLE_INCREMENT_SIZE)) };
        let sizes: Vec<u32> = (0..5).map(|t| size(&DEVICE, t)).collect();
        assert_eq!(sizes, [32, 16, 32, 32, 32]);
    }
}
