//! A command list's recording, as pure logic (docs/shader-draw-form.md
//! §9.5, §9.9 step 4).
//!
//! The title records its lists by calling list methods. Each settled method
//! becomes one [`Command`]; payloads the title passes by pointer are copied
//! into the recording's byte arena at call time, as a [`Span`]. [`Bound`]
//! folds commands into the state a draw would see, and [`draw_refusal`] says
//! why a draw cannot be made from it.
//!
//! A variant is added only for a slot whose signature a run settled on the
//! trace side (§9.3). Slot numbers below are the console list's; run 62 settled
//! each one on the trace side. `anaconda-api` serves slots 21, 22, 23, 25
//! and 50, whose call sites run 63 read, 32, 33, 34 and 52, whose call
//! sites run 68 read, 12 and 48, whose call sites run 69 read, 14, 20,
//! 35 and 44, whose call sites run 78 read, 13, 40 and 47, whose call
//! sites run 83 read, and 71, whose call site run 88 read; 146, whose
//! record shape at the call site run 88 read (it is served only behind
//! the recording switch, and its buffer group and layout 0x1f stay refused
//! and counted until a later PR); the others are not served until their
//! call site is read (§9.2).

use anaconda_pipeline::launch::{
    SlotMask, SlotsNamed, WriteSlots, NO_SLOTS_NAMED, WRITE_SLOTS_HEAP, WRITE_SLOT_TABLES,
};
use anaconda_pipeline::root_signature::Descriptor;
use std::collections::BTreeMap;
use std::fmt;

pub mod barrier;
pub mod copy;
pub mod dump;
pub mod evidence;
pub mod indirect;
pub mod learned;
pub mod query;
pub mod replay;
pub mod resolve;
pub mod shader_view;
mod stale_bytes;
pub mod table;
pub mod target;
pub mod view;

/// The most payload bytes one recording keeps. A copy past it is refused,
/// never cut short, so a replay never reads half a payload.
pub const ARENA_BYTES_MAX: usize = 1 << 20;

/// The most descriptor heaps bound at once: D3D12 binds at most one
/// shader-visible CBV/SRV/UAV heap and one sampler heap.
pub const DESCRIPTOR_HEAPS_MAX: usize = 2;

/// The bytes of one `D3D12_VERTEX_BUFFER_VIEW`: a u64 address, a u32 size
/// and a u32 stride.
pub const VERTEX_BUFFER_VIEW_BYTES: usize = 16;

/// The bytes of one `D3D12_INDEX_BUFFER_VIEW`: a u64 address, a u32 size
/// and a u32 format.
pub const INDEX_BUFFER_VIEW_BYTES: usize = 16;

/// Where a buffer view's address starts. An index and a vertex buffer
/// view are both `{u64 address, u32 size, u32 format or stride}`.
pub const VIEW_ADDRESS_AT: usize = 0;
/// Where a buffer view's size starts.
pub const VIEW_SIZE_AT: usize = 8;
/// Where a buffer view's last field, the index format or the vertex
/// stride, starts.
pub const VIEW_LAST_AT: usize = 12;

/// The bytes of one `D3D12_VIEWPORT`: six f32.
pub const VIEWPORT_BYTES: usize = 24;

/// The bytes of one `RECT`: four i32.
pub const RECT_BYTES: usize = 16;

/// The bytes of a blend factor: four f32.
pub const BLEND_FACTOR_BYTES: usize = 16;

/// The bytes of one CPU descriptor handle.
pub const CPU_HANDLE_BYTES: usize = 8;

/// The bytes of a clear colour: four f32.
pub const CLEAR_COLOR_BYTES: usize = 16;

/// The most viewports or scissor rectangles one call sets
/// (`D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE`). With
/// [`VIEWPORT_BYTES`] it caps one copy at 384 bytes.
pub const VIEWPORTS_MAX: u32 = 16;

/// The most render targets one call binds
/// (`D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT`).
pub const RENDER_TARGETS_MAX: u32 = 8;

/// The bytes of one f32, i32 or u32 in a payload.
const WORD_BYTES: usize = 4;

/// The input assembler's vertex buffer slots
/// (`D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT`).
pub const VERTEX_INPUT_SLOTS: u32 = 32;

/// The most thread groups a dispatch takes in each dimension
/// (`D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION`).
pub const DISPATCH_GROUPS_MAX: u32 = 65535;

/// The bytes of one indirect mesh dispatch's argument: three u32 group
/// counts, x, y, z (`D3D12_DISPATCH_MESH_ARGUMENTS`; run 182 logged a
/// 12-byte stride).
pub const MESH_ARGUMENT_BYTES: u64 = 12;

/// The largest stencil reference: a stencil plane holds 8 bits.
pub const STENCIL_REF_MAX: u32 = 0xff;

/// The sample mask that masks no sample: a new list's, and a host
/// pipeline's own.
pub const SAMPLE_MASK_ALL: u64 = u64::MAX;

/// The most parameters a root signature holds: D3D12 caps it at 64 dwords
/// and each parameter costs at least one.
pub const ROOT_PARAMETERS_MAX: u32 = 64;

/// The most 32-bit root constants one call sets: a root signature holds at
/// most 64 dwords.
pub use anaconda_pipeline::launch::ROOT_CONSTANTS_MAX;

/// The bytes of one 32-bit root constant.
pub const ROOT_CONSTANT_BYTES: usize = WORD_BYTES;

/// A byte range in a [`Recording`]'s arena.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    /// The first byte's offset in the arena.
    pub start: usize,
    /// The number of bytes.
    pub len: usize,
}

impl Span {
    /// The `index`th element of `size` bytes in this span, or `None` when
    /// it does not lie wholly inside the span. Arena bounds are checked when
    /// the bytes are read ([`Recording::bytes`]).
    pub fn element(self, index: usize, size: usize) -> Option<Span> {
        let offset = index.checked_mul(size)?;
        if offset.checked_add(size)? > self.len {
            return None;
        }
        Some(Span {
            start: self.start.checked_add(offset)?,
            len: size,
        })
    }
}

/// A bound pipeline object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pipeline {
    /// The number of its description in `anaconda-api`'s shader module.
    pub description: usize,
    /// Whether the host pipeline carries all of the title's pipeline state
    /// (§9.6). The api side knows this from the description at bind time.
    pub state_carried: bool,
    /// The description's primitive topology type, as D3D12 numbers it
    /// (triangle when its stream names none), or the console's rectangle
    /// list (`anaconda_pipeline::TOPOLOGY_RECTANGLE`).
    pub topology_type: u32,
    /// Set when its input layout gives its vertex shader another fetch
    /// plan than its description's entries were made with (design
    /// vertex-fetch.md F3): its draws are dropped as
    /// [`replay::Unresolved::LayoutChanged`].
    pub plan_changed: Option<PlanChanged>,
    /// Whether it is a mesh pipeline (docs/shader-draw-form.md §12): its
    /// stream holds the console's primitive shader record, and its
    /// description's entries are a mesh shader's, drawn by mesh
    /// dispatches ([`Command::DispatchMesh`]), not by draw calls.
    pub mesh: bool,
    /// Whether its stream tests depth or stencil but names no depth
    /// format: the host pipeline tests nothing, as the console does with no
    /// depth target, and a draw with one bound is refused
    /// ([`Refusal::DepthTargetUnnamed`]).
    pub depth_unnamed: bool,
    /// Whether it is a rectangle pipeline whose stream asks to cull back
    /// faces, which its host pipeline leaves out
    /// (`anaconda_pipeline::rectangle_cull_ignored`): each made draw under
    /// it is counted (`Hatch::RectangleCullAssumed`).
    pub rectangle_cull_ignored: bool,
}

/// Why a mesh pipeline has no description ([`Command::MeshPipeline`]), as
/// its creation found it (docs/shader-draw-form.md §12.4 step 25). Replay
/// refuses its mesh dispatches by a name for each, so a run tells which
/// fix would draw them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshGap {
    /// Its stream holds the primitive shader record, no pixel shader and
    /// no depth format, so it draws nothing. No draw entries were tried;
    /// with a depth format it is described depth-only (§12.4 step 27).
    NoPixelShader,
    /// Its stream gives no draw entries: no readable code, a target format
    /// with no export format, or a blend the entries cannot make. Creation
    /// logs which, once a pipeline. One whose mesh or pixel entry cannot be
    /// lowered is described, and found out at its first draw
    /// (docs/shader-draw-form.md §12.4 step 75).
    EntriesRefused,
}

/// A bound compute pipeline (compute replay plan C3): its program's number,
/// one for each distinct code, and what the api side made of the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputePipeline {
    /// The program's number (`[shader] compute program N` in the log).
    pub program: usize,
    /// Whether it has a compute entry, and if not, why.
    pub form: ComputeForm,
    /// What a refused dispatch of it may write (docs/shader-draw-form.md
    /// §12.4 step 18).
    pub writes: ProgramWrites,
    /// Whether its launch names the view heap's base (a kind 5 row,
    /// `anaconda_pipeline::launch::SourceKind::ViewHeap`): the queue then
    /// reads the heap's first records as it reads a table, and what it
    /// may write is named by them too (§12.4 step 21).
    pub view_heap: bool,
}

impl ComputePipeline {
    /// The write slots of its table at root parameter `index`
    /// ([`ProgramSlots::write_slots`] of `slots`, its program's entry on
    /// the recording), the view heap's at [`table::VIEW_HEAP_INDEX`]. With
    /// no entry, every slot: the answer that cannot name too little. For a
    /// parameter past those kept: none when its writes are named, since a
    /// store through one leaves them not known; else every slot.
    pub fn write_slots_of(&self, slots: Option<&ProgramSlots>, index: u32) -> SlotMask {
        let kept = if index == table::VIEW_HEAP_INDEX {
            Some(WRITE_SLOTS_HEAP)
        } else {
            usize::try_from(index)
                .ok()
                .filter(|&index| index < WRITE_SLOT_TABLES)
        };
        let past = match self.writes {
            ProgramWrites::Named | ProgramWrites::Partly => SlotMask::NONE,
            ProgramWrites::Unknown | ProgramWrites::PartlyUnknown => SlotMask::ALL,
        };
        match (kept, slots) {
            (Some(index), Some(slots)) => slots.write_slots[index],
            (Some(_), None) => SlotMask::ALL,
            (None, _) => past,
        }
    }
}

/// What the queue and replay read of a compute program's tables, kept on
/// the recording by program ([`Recording::program_slots`]) and not in its
/// bind, so a [`Command`] does not grow (docs/shader-draw-form.md §12.4
/// step 41): the readers are in this crate and cannot see the api's
/// programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramSlots {
    /// The slots of each of its tables, and of the view heap's first
    /// records, that its buffer stores go through, a mask a table by root
    /// parameter, then the heap's ([`WriteSlots`],
    /// `anaconda_shader::ComputeWrites::slots`): what it may write is
    /// named by the writable records in a table's own write slots only,
    /// and only those are tested (§12.4 steps 33 and 34). All 0 when its
    /// writes are not known ([`ProgramWrites::Unknown`]). Read by
    /// [`ComputePipeline::write_slots_of`].
    pub write_slots: WriteSlots,
    /// How many slots of each table its launch rows name, by root
    /// parameter ([`SlotsNamed`]): how much of each table the queue reads
    /// for it.
    pub slots_named: SlotsNamed,
}

impl Default for ProgramSlots {
    /// No write slot and no slot named.
    fn default() -> Self {
        ProgramSlots {
            write_slots: WriteSlots::default(),
            slots_named: NO_SLOTS_NAMED,
        }
    }
}

/// Write slots with every slot read by default of table 0 and of the
/// heap: a test's writer tested and named through each. Other tables get
/// none, since a table stored through must be bound for its writes to be
/// named.
#[cfg(test)]
pub(crate) const ALL_WRITE_SLOTS: WriteSlots = {
    let read = SlotMask((1 << table::DESCRIPTORS_READ) - 1);
    let mut slots = [SlotMask::NONE; WRITE_SLOT_TABLES + 1];
    slots[0] = read;
    slots[WRITE_SLOTS_HEAP] = read;
    slots
};

/// A program's entry with [`ALL_WRITE_SLOTS`] and no slot named.
#[cfg(test)]
pub(crate) const ALL_PROGRAM_SLOTS: ProgramSlots = ProgramSlots {
    write_slots: ALL_WRITE_SLOTS,
    slots_named: NO_SLOTS_NAMED,
};

/// What a refused dispatch of a compute program may write, by its code
/// (docs/shader-draw-form.md §12.4 step 18).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramWrites {
    /// Not known: its rows or its code were not read, a row is a root
    /// view's or of a kind not known, or a write it reaches goes through a
    /// descriptor not loaded off a table or the view heap's base within the
    /// slots a write mask has a bit for (`anaconda_pipeline::launch::SlotMask`).
    Unknown,
    /// Only through the writable views the queue reads in its tables, and
    /// in the view heap's first records for one whose launch names the
    /// heap ([`ComputePipeline::view_heap`]).
    Named,
    /// As [`ProgramWrites::Named`], but the owner has named it as a
    /// partial writer (`ANACONDA_PARTIAL_WRITERS`): a refused dispatch of
    /// it leaves what it names fresh, each later read counted
    /// `Hatch::ComputePartialWriter`.
    Partly,
    /// Not known, as [`ProgramWrites::Unknown`], but the owner has named it
    /// a partial writer (`ANACONDA_PARTIAL_WRITERS`): a dispatch of it
    /// refused only for its group-shared form stales nothing, each counted
    /// `Hatch::GroupSharedPassSkipped` (docs/shader-draw-form.md §12.4
    /// step 28).
    PartlyUnknown,
}

/// What the api side made of a compute program (compute replay plan C3,
/// section 2.2): the reasons replay refuses its dispatches by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeForm {
    /// It has a compute entry, lowered at its first use
    /// (docs/shader-draw-form.md §12.4 step 76).
    Waves,
    /// It has no compute entry (logged once a program): its container was
    /// not read, or its threads a group or launch SGPR rows were not read as
    /// the plan reads them.
    Undescribed,
    /// Its groups have more threads than a compute entry runs together
    /// (docs/shader-draw-form.md §12.4 steps 35 and 133), which no D3D
    /// compute shader's have.
    GroupShared,
}

/// The input layouts of a pipeline whose fetch plan is not its entries'
/// (design vertex-fetch.md F3), by the numbers the api side's log gives
/// them; `None` for a pipeline with no input layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanChanged {
    /// The layout the entries were planned with: the first seen with
    /// their code.
    pub entries: Option<usize>,
    /// The pipeline's own layout.
    pub pipeline: Option<usize>,
}

/// Bound render targets and depth target, as `OMSetRenderTargets` takes
/// them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderTargets {
    /// How many render targets.
    pub count: u32,
    /// The CPU descriptor handles, u64 each: `count` of them, or one when
    /// `single_range` is set. `None` when the title passed none.
    pub handles: Option<Span>,
    /// The handles are `count` descriptors in a row from the first one.
    pub single_range: bool,
    /// The depth target's CPU descriptor handle, `None` for none.
    pub depth: Option<u64>,
    /// What each render target's descriptor held at the call, one
    /// [`target::ENTRY_BYTES`] entry for each of `count` targets (stepped
    /// one descriptor at a time for a single range); `None` with none.
    pub views: Option<Span>,
    /// What the depth target's descriptor held at the call, one
    /// [`target::ENTRY_BYTES`] entry; `None` with no depth target.
    pub depth_view: Option<Span>,
}

/// A primitive topology slot 20 sets. Only the values runs 78 and 181
/// proved are named; the handler leaves every other value unserved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    /// `D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST`.
    TriangleList,
    /// `D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP`: run 181's four-vertex
    /// full-target passes. No carried pipeline cuts strips (a strip cut
    /// value is refused), so an index never restarts one.
    TriangleStrip,
    /// The console's rectangle list, which D3D12 does not have: three
    /// vertices are three corners of a rectangle. Recorded, and replayed
    /// as a triangle list under a rectangle pipeline, whose geometry entry
    /// makes each fourth corner (design/rect-list.md §5).
    RectangleList,
}

impl Topology {
    /// The list method's number for a triangle list, as on the PC.
    pub const TRIANGLE_LIST_VALUE: u32 = 4;
    /// The list method's number for a triangle strip, as on the PC (run
    /// 181).
    pub const TRIANGLE_STRIP_VALUE: u32 = 5;
    /// The list method's number for the console's rectangle list: the
    /// console GPU's own primitive number, passed through (run 78).
    pub const RECTANGLE_LIST_VALUE: u32 = 0x11;

    /// The topology the list method's `value` names, when it is a proven
    /// one.
    pub fn of(value: u32) -> Option<Topology> {
        match value {
            Self::TRIANGLE_LIST_VALUE => Some(Topology::TriangleList),
            Self::TRIANGLE_STRIP_VALUE => Some(Topology::TriangleStrip),
            Self::RECTANGLE_LIST_VALUE => Some(Topology::RectangleList),
            _ => None,
        }
    }
}

impl fmt::Display for Topology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Topology::TriangleList => "triangle list",
            Topology::TriangleStrip => "triangle strip",
            Topology::RectangleList => "rectangle list",
        })
    }
}

/// An index format slot 47 binds: the two its one call site passes
/// (run 78). Only R16 has logged calls (run 83), so only R16 is served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexFormat {
    /// `DXGI_FORMAT_R16_UINT`.
    R16,
    /// `DXGI_FORMAT_R32_UINT`.
    R32,
}

impl IndexFormat {
    /// `DXGI_FORMAT_R16_UINT`'s number.
    pub const R16_VALUE: u32 = 0x39;
    /// `DXGI_FORMAT_R32_UINT`'s number.
    pub const R32_VALUE: u32 = 0x2a;

    /// The format the view's `value` names, when it is the served one:
    /// R16. R32 stays unserved, so it marks the list, until a run logs an
    /// R32 view (§9.2 item 2).
    pub fn of(value: u32) -> Option<IndexFormat> {
        (value == Self::R16_VALUE).then_some(IndexFormat::R16)
    }

    /// The format's DXGI number.
    pub fn value(self) -> u32 {
        match self {
            IndexFormat::R16 => Self::R16_VALUE,
            IndexFormat::R32 => Self::R32_VALUE,
        }
    }

    /// The bytes of one index.
    pub fn bytes(self) -> u64 {
        match self {
            IndexFormat::R16 => 2,
            IndexFormat::R32 => 4,
        }
    }
}

/// An index buffer view slot 47 binds, read from the title's 16 bytes at
/// the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexBuffer {
    /// The buffer's GPU virtual address, as the title gave it.
    pub address: u64,
    /// The buffer's bytes, more than 0.
    pub size: u32,
    /// The index format.
    pub format: IndexFormat,
}

impl IndexBuffer {
    /// The view the [`INDEX_BUFFER_VIEW_BYTES`] of `view` hold, when its
    /// format is served and its size is not 0; the address is the
    /// caller's to check.
    pub fn of_view(view: &[u8]) -> Option<IndexBuffer> {
        if view.len() != INDEX_BUFFER_VIEW_BYTES {
            return None;
        }
        let size = u32_at(view, VIEW_SIZE_AT);
        Some(IndexBuffer {
            address: u64_at(view, VIEW_ADDRESS_AT),
            size: (size != 0).then_some(size)?,
            format: IndexFormat::of(u32_at(view, VIEW_LAST_AT))?,
        })
    }

    /// Whether `indices` indices from `start_index` lie inside the buffer.
    pub fn holds(&self, start_index: u32, indices: u32) -> bool {
        let end = u64::from(start_index) + u64::from(indices);
        end * self.format.bytes() <= u64::from(self.size)
    }
}

/// A vertex buffer view slot 48 binds, read from the title's
/// [`VERTEX_BUFFER_VIEW_BYTES`] at the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexBuffer {
    /// The buffer's GPU virtual address, as the title gave it.
    pub address: u64,
    /// The view's bytes.
    pub size: u32,
    /// The bytes from one vertex to the next.
    pub stride: u32,
}

impl VertexBuffer {
    /// The view the [`VERTEX_BUFFER_VIEW_BYTES`] of `view` hold, as they
    /// are: the address, size and stride are the caller's to check.
    pub fn of_view(view: &[u8]) -> Option<VertexBuffer> {
        (view.len() == VERTEX_BUFFER_VIEW_BYTES).then(|| VertexBuffer {
            address: u64_at(view, VIEW_ADDRESS_AT),
            size: u32_at(view, VIEW_SIZE_AT),
            stride: u32_at(view, VIEW_LAST_AT),
        })
    }
}

/// One recorded list method. Handles and object identities are plain
/// numbers the api side gives; payloads passed by pointer are [`Span`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    /// Slot 12, `DrawInstanced(u32 vertices, u32 instances, u32 start
    /// vertex, u32 start instance)`. A draw is work, not bound state; its
    /// numbers go to [`draw_refusal`] with the state bound before it.
    Draw {
        vertices: u32,
        instances: u32,
        start_vertex: u32,
        start_instance: u32,
    },
    /// Slot 13, `DrawIndexedInstanced(u32 indices, u32 instances, u32 start
    /// index, i32 base vertex, u32 start instance)`, the last two in stack
    /// words. Work, as [`Command::Draw`] is; replay refuses it with no
    /// index buffer bound (slot 47), or with indices past the buffer.
    DrawIndexed {
        indices: u32,
        instances: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    },
    /// Slot 61, `ExecuteIndirect` of one draw, `indexed` or not, whose
    /// numbers lie at `offset` in the `arguments` buffer resource, which the
    /// GPU may write before the list runs. Work, as [`Command::Draw`] is;
    /// replay refuses every one by name ([`replay::Unresolved::DrawIndirect`],
    /// docs/shader-draw-form.md §12.4 step 81).
    DrawIndirect {
        arguments: u64,
        offset: u64,
        indexed: bool,
    },
    /// Slot 14, `Dispatch(u32 x, u32 y, u32 z)`: the thread group counts,
    /// each 1 to [`DISPATCH_GROUPS_MAX`]. A dispatch is work, not bound
    /// state; replay refuses it until compute work is replayed.
    Dispatch { x: u32, y: u32, z: u32 },
    /// Slot 61, `ExecuteIndirect` of one dispatch whose group counts lie at
    /// `offset` in the `arguments` buffer resource, which the GPU may write
    /// before the list runs. Work, like [`Command::Dispatch`], and refused
    /// by replay with it.
    DispatchIndirect { arguments: u64, offset: u64 },
    /// Slot 129, `DispatchMesh(u32 x, u32 y, u32 z)`: the thread group
    /// counts of a mesh dispatch, each 1 to [`DISPATCH_GROUPS_MAX`], drawn
    /// with the mesh pipeline bound before it ([`Pipeline::mesh`], or
    /// [`Command::MeshPipeline`] when it has no description). Work,
    /// not bound state; replay hands one of `x` groups to the host as a
    /// [`replay::MeshDraw`] (docs/shader-draw-form.md §12.4 step 4).
    DispatchMesh { x: u32, y: u32, z: u32 },
    /// Slot 61, `ExecuteIndirect` of one mesh dispatch whose group counts
    /// lie at `offset` in the `arguments` buffer resource. Work, like
    /// [`Command::DispatchMesh`]: replay makes it as one, from the counts
    /// it reads where the queue found them when the list was executed
    /// ([`Recording::argument`], compute replay plan C6). `buffer` is the
    /// arguments buffer's title address, for the log.
    DispatchMeshIndirect {
        arguments: u64,
        offset: u64,
        buffer: u64,
    },
    /// Slot 20, `IASetPrimitiveTopology(u32 topology)`.
    Topology(Topology),
    /// Slot 20 with a value that is not served: the topology set before it
    /// no longer holds, so no draw after it uses that one.
    NoTopology,
    /// Slot 21, `RSSetViewports(u32 count, *const D3D12_VIEWPORT)`: the
    /// viewports, 24 bytes each.
    Viewports(Span),
    /// Slot 22, `RSSetScissorRects(u32 count, *const RECT)`: the
    /// rectangles, 16 bytes each.
    Scissors(Span),
    /// Slot 23, `OMSetBlendFactor(*const [f32; 4])`: the 16 bytes.
    BlendFactor(Span),
    /// Slot 24, `OMSetStencilRef(u32)`: the reference, 0 to
    /// [`STENCIL_REF_MAX`].
    StencilRef(u32),
    /// Slot 70, `OMSetDepthBounds(f32 min, f32 max)`: the bounds' bits,
    /// each in [0, 1], the least first.
    DepthBounds([u32; 2]),
    /// Slot 142, a console-only 64-bit sample mask, any value
    /// (docs/shader-draw-form.md §12.4 step 57). All ones masks no sample;
    /// replay refuses a draw under any other ([`Refusal::SampleMask`]).
    SampleMask(u64),
    /// Slot 25, `SetPipelineState(pipeline object)`.
    Pipeline(Pipeline),
    /// Slot 25 called with a pipeline the recording cannot describe: a
    /// compute pipeline whose code was not read, a graphics pipeline whose
    /// stream gives no draw entries, or no pipeline object at all. It
    /// unbinds, so no draw or dispatch after it is made with the pipeline
    /// bound before it.
    NoPipeline,
    /// Slot 25 called with a compute pipeline whose code was read: its
    /// program's number and form. It unbinds the graphics pipeline as
    /// [`Command::NoPipeline`] does; replay decodes the dispatches after
    /// it (compute replay plan C3) and names the program when it logs them
    /// (docs/shader-draw-form.md §12.4 step 7).
    ComputePipeline(ComputePipeline),
    /// Slot 25 called with a mesh pipeline with no description: one whose stream holds the console's primitive shader record,
    /// which a mesh dispatch draws with (docs/shader-draw-form.md §12). It
    /// unbinds the graphics pipeline as [`Command::NoPipeline`] does; a
    /// draw after it and a mesh dispatch after it are refused by name. A
    /// mesh pipeline with a description binds as
    /// [`Command::Pipeline`], with [`Pipeline::mesh`] set. It carries why
    /// the pipeline has no description.
    MeshPipeline(MeshGap),
    /// Slot 32 (PC slot 28), `SetDescriptorHeaps(u32 count, *const *heap)`:
    /// the heaps by id, in order, `None` past the count, and the span of
    /// the CBV/SRV/UAV heap among them, `None` when none is: its start is
    /// what a launch's view heap row holds
    /// (docs/shader-draw-form.md §12.4 steps 21, 43 and 104).
    DescriptorHeaps {
        ids: [Option<u64>; DESCRIPTOR_HEAPS_MAX],
        view_heap: Option<ViewHeap>,
    },
    /// Slot 33 (PC slot 29), `SetComputeRootSignature`, by id.
    ComputeRootSignature(u64),
    /// Slot 34 (PC slot 30), `SetGraphicsRootSignature`, by id.
    GraphicsRootSignature(u64),
    /// Slot 35 (PC slot 31), `SetComputeRootDescriptorTable(u32 index,
    /// u64 GPU descriptor handle)`.
    ComputeRootTable { index: u32, handle: u64 },
    /// Slot 36 (PC slot 32), `SetGraphicsRootDescriptorTable(u32 index,
    /// u64 GPU descriptor handle)`.
    GraphicsRootTable { index: u32, handle: u64 },
    /// Slot 44, a graphics root view: `(u32 index, u64 GPU virtual
    /// address)`, with the kind the bound graphics root signature's
    /// parameter at `index` gives it when the call is recorded: `None` when
    /// no signature is bound, its layout was not read, the index is past
    /// its parameters or the parameter is not a root view. Replay refuses
    /// a draw with a view bound that is not a CBV or SRV.
    GraphicsRootView {
        index: u32,
        address: u64,
        kind: Option<Descriptor>,
    },
    /// Slot 40 (PC slot 36), `SetGraphicsRoot32BitConstants(u32 index, u32
    /// count, *const u32, u32 offset)`, at offset 0, the only one served:
    /// the constants, [`ROOT_CONSTANT_BYTES`] each, copied at the call.
    GraphicsRootConstants { index: u32, values: Span },
    /// Slot 39 (PC slot 35), `SetComputeRoot32BitConstants`, as
    /// [`Command::GraphicsRootConstants`] for the compute root signature.
    /// No dispatch is replayed: [`Bound`] folds it for the dispatch log.
    ComputeRootConstants { index: u32, values: Span },
    /// Slot 47 (PC slot 43), `IASetIndexBuffer(*const
    /// D3D12_INDEX_BUFFER_VIEW)`: the view, or `None` for a null view,
    /// which unbinds.
    IndexBuffer(Option<IndexBuffer>),
    /// Slot 48 (PC slot 44), `IASetVertexBuffers(u32 start, u32 count,
    /// *const D3D12_VERTEX_BUFFER_VIEW)`: `count` views of
    /// [`VERTEX_BUFFER_VIEW_BYTES`], or `None` to unbind `count` slots.
    VertexBuffers {
        start: u32,
        count: u32,
        views: Option<Span>,
    },
    /// Slot 50 (PC slot 46), `OMSetRenderTargets`.
    RenderTargets(RenderTargets),
    /// Slot 52 (PC slot 48), `ClearRenderTargetView(CPU handle, *const
    /// [f32; 4], u32 rects, *const RECT)`: the 16 colour bytes, the
    /// rectangles, 16 bytes each, an empty span for the whole target, and
    /// what the handle's descriptor held at the call, one
    /// [`target::ENTRY_BYTES`] entry. A clear is work, not bound state.
    ClearRenderTarget {
        handle: u64,
        color: Span,
        rects: Span,
        view: Span,
    },
    /// Slot 51 (PC slot 47), `ClearDepthStencilView(CPU handle, flags, f32
    /// depth, u8 stencil, u32 rects, *const RECT)` of the whole target:
    /// `flags` the D3D12 clear flags (1 depth, 2 stencil), `depth` the f32's
    /// bits. `view` is what the handle's descriptor held at the call, one
    /// [`target::ENTRY_BYTES`] entry. A clear is work, not bound state.
    ClearDepthStencil {
        handle: u64,
        flags: u8,
        depth: u32,
        stencil: u8,
        view: Span,
    },
    /// Slot 71, a 32-bit value the queue writes to `address` when the list
    /// is executed (run 88). It binds nothing and is not draw work: the
    /// queue makes it from [`Recording::writes`], replay skips it.
    WriteValue { address: u64, value: u32 },
    /// Slot 146, `Barrier(u32 group count, *const D3D12_BARRIER_GROUP)`:
    /// the one texture group's records,
    /// [`barrier::TEXTURE_BARRIER_BYTES`] each, copied at the call. It
    /// binds nothing and is not draw work: replay applies it in order.
    Barrier(Span),
    /// Slot 146's buffer group of `records` records, one command a group,
    /// each on a host resource object: checked at the call and applied as
    /// nothing, since
    /// the host keeps no state for title buffers
    /// ([`barrier::BUFFER_GROUP`]). It binds nothing and is not draw work.
    /// `entries` holds a [`barrier::BufferEntry`] a record in the arena:
    /// replay follows which buffers are open for unordered access by them
    /// (compute replay plan C6), and logs them before an indirect mesh
    /// dispatch.
    BufferBarrier { records: u32, entries: Span },
    /// Slot 15, `CopyBufferRegion(dst, u64 dst offset, src, u64 src offset,
    /// u64 bytes)` between two buffers over title memory (run 143). It
    /// binds nothing and is not draw work: the queue makes it on the CPU
    /// at the execute ([`Recording::copies`]), replay skips it.
    CopyBuffer(copy::BufferCopy),
    /// Slot 86, `CopyResource(dst, src)`, and slot 85,
    /// `CopyTextureRegion(dst location, u32 x, y, z, src location, box)`,
    /// into a texture (docs/shader-draw-form.md §12.4 step 128). `textures`
    /// holds the two resources as [`copy::TextureCopy::recorded`] keeps
    /// them. It binds nothing and is not draw work: replay hands it to the
    /// host in command order.
    CopyTexture {
        copied: copy::Copied,
        textures: Span,
    },
    /// Slot 72, `(u64 address, 0, 0, stack 1)`: a timestamp written to the
    /// 8 bytes at `address` (run 177's call site: the title's timestamp
    /// query path, which has no query heap). It binds nothing and is not
    /// draw work: the queue writes it at the execute
    /// ([`Recording::timestamps`]), replay skips it.
    Timestamp { address: u64 },
    /// Slot 72, `(u64 address, u32 value, 0x800, stack 0)`: `value` written
    /// to the 8 bytes at `address` for another list's slot 74 wait on it
    /// (run 186's lists). It binds nothing and is not draw work: the queue
    /// writes it at the execute ([`Recording::signals`]), replay skips it.
    Signal { address: u64, value: u64 },
    /// Slot 28, `BeginQuery(heap, type, index)`: the draws from here to the
    /// query's end are counted in it (docs/shader-draw-form.md §12.4 step
    /// 126). It binds nothing and is not draw work.
    BeginQuery(query::Query),
    /// Slot 29, `EndQuery(heap, type, index)`, as [`Command::BeginQuery`].
    EndQuery(query::Query),
    /// Slot 30, `ResolveQueryData(heap, type, u32 start, u32 count, buffer,
    /// u64 offset)`: the results of queries ended before it, written to a
    /// buffer in host memory. It binds nothing and is not draw work: replay
    /// says which host queries hold them, and the queue writes them once
    /// the host GPU has run ([`Recording::resolves`]).
    ResolveQueries(query::Resolve),
    /// Slot 74, `(u64 address, 7, u64 value, stack 0 or 1)`: a wait until
    /// the 64-bit value at `address` is at least `value` (7, greater or
    /// equal). The queue checks it at the execute and counts it when unmet,
    /// as lists run in submit order on the CPU's view and cannot block
    /// ([`Recording::waits`]). It binds nothing and is not draw work.
    Wait { address: u64, value: u64 },
    /// Slot 146 was called and not recorded (it also marks the list): a
    /// barrier on resources replay cannot name, so from here on no host
    /// resource is known to be in the state the title's barriers assume.
    LostBarrier,
}

/// Why a payload was not copied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaFull {
    /// The payload's bytes.
    pub needed: usize,
    /// The bytes the arena held already.
    pub used: usize,
}

impl fmt::Display for ArenaFull {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "a {}-byte payload does not fit: the list holds {} of {ARENA_BYTES_MAX} payload bytes",
            self.needed, self.used
        )
    }
}

impl std::error::Error for ArenaFull {}

/// A list's commands, in call order, and the payload bytes they name.
#[derive(Debug, Default)]
pub struct Recording {
    commands: Vec<Command>,
    arena: Vec<u8>,
    /// Each slot's first call that was not recorded, in call order.
    marks: Vec<Mark>,
    /// Where the last execute found each indirect dispatch's group
    /// counts, by command index, in order.
    arguments: Vec<(usize, indirect::Argument)>,
    /// What the last execute read of the compute root tables of each
    /// logged dispatch, by command index, in order.
    dispatch_tables: Vec<(usize, Vec<table::TableRead>)>,
    /// What the queue and replay read of each compute program bound in
    /// the list, by program number.
    programs: BTreeMap<usize, ProgramSlots>,
}

/// The first call at a list slot that was not recorded (§9.9 step 11): an
/// unserved slot, or a served slot whose check failed. It lasts to the
/// list's reset, because the call may have set state any later draw or
/// clear depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    /// The list method's slot.
    pub slot: usize,
    /// How many commands were recorded before it.
    pub at: usize,
}

impl Recording {
    /// An empty recording.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `command`.
    pub fn push(&mut self, command: Command) {
        self.commands.push(command);
    }

    /// Keeps `slots` for compute program `program`, bound in the list.
    pub fn set_program_slots(&mut self, program: usize, slots: ProgramSlots) {
        self.programs.insert(program, slots);
    }

    /// What was kept for compute program `program` ([`ProgramSlots`]),
    /// `None` when its bind kept nothing.
    pub fn program_slots(&self, program: usize) -> Option<&ProgramSlots> {
        self.programs.get(&program)
    }

    /// Marks the recording: list method `slot` was called and not
    /// recorded. Only each slot's first mark is kept; every command after
    /// it is after a mark either way.
    pub fn mark(&mut self, slot: usize) {
        if self.marks.iter().all(|m| m.slot != slot) {
            let at = self.commands.len();
            self.marks.push(Mark { slot, at });
        }
    }

    /// The slot of the first mark that comes before command `index`, if
    /// any.
    pub fn marked_before(&self, index: usize) -> Option<usize> {
        self.marks_before(index).next()
    }

    /// Every slot with a mark before command `index`, in call order: the
    /// calls that each have to be served before that command is made
    /// (docs/shader-draw-form.md §12.4 step 129).
    pub fn marks_before(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        let before = self.marks.iter().take_while(move |m| m.at <= index);
        before.map(|m| m.slot)
    }

    /// Copies `bytes` into the arena, or refuses the whole copy when it
    /// would pass [`ARENA_BYTES_MAX`].
    pub fn copy(&mut self, bytes: &[u8]) -> Result<Span, ArenaFull> {
        let used = self.arena.len();
        if bytes.len() > ARENA_BYTES_MAX - used {
            return Err(ArenaFull {
                needed: bytes.len(),
                used,
            });
        }
        self.arena.extend_from_slice(bytes);
        Ok(Span {
            start: used,
            len: bytes.len(),
        })
    }

    /// The commands, in call order.
    pub fn commands(&self) -> &[Command] {
        &self.commands
    }

    /// The compute root signature's id the last slot 33 call bound.
    pub fn compute_root_signature(&self) -> Option<u64> {
        self.commands.iter().rev().find_map(|c| match c {
            Command::ComputeRootSignature(id) => Some(*id),
            _ => None,
        })
    }

    /// The graphics root signature's id the last slot 34 call bound.
    pub fn graphics_root_signature(&self) -> Option<u64> {
        self.commands.iter().rev().find_map(|c| match c {
            Command::GraphicsRootSignature(id) => Some(*id),
            _ => None,
        })
    }

    /// How many draws and dispatches are recorded: the work that is
    /// dropped when the recording is never executed.
    pub fn work(&self) -> u64 {
        let work = |c: &&Command| {
            matches!(
                c,
                Command::Draw { .. }
                    | Command::DrawIndexed { .. }
                    | Command::DrawIndirect { .. }
                    | Command::Dispatch { .. }
                    | Command::DispatchIndirect { .. }
                    | Command::DispatchMesh { .. }
                    | Command::DispatchMeshIndirect { .. }
            )
        };
        self.commands.iter().filter(work).count() as u64
    }

    /// The value writes (slot 71) as `(address, value)`, in call order,
    /// whether or not they come after the mark: a write reads no bound
    /// state.
    pub fn writes(&self) -> impl Iterator<Item = (u64, u32)> + '_ {
        self.commands.iter().filter_map(|c| match *c {
            Command::WriteValue { address, value } => Some((address, value)),
            _ => None,
        })
    }

    /// The timestamp addresses (slot 72), in call order, whether or not
    /// they come after the mark: a timestamp reads no bound state.
    pub fn timestamps(&self) -> impl Iterator<Item = u64> + '_ {
        self.commands.iter().filter_map(|c| match *c {
            Command::Timestamp { address } => Some(address),
            _ => None,
        })
    }

    /// The signals (slot 72's value form) as `(address, value)`, in call
    /// order, whether or not they come after the mark.
    pub fn signals(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.commands.iter().filter_map(|c| match *c {
            Command::Signal { address, value } => Some((address, value)),
            _ => None,
        })
    }

    /// The waits (slot 74) as `(address, value)`, in call order, whether
    /// or not they come after the mark.
    pub fn waits(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.commands.iter().filter_map(|c| match *c {
            Command::Wait { address, value } => Some((address, value)),
            _ => None,
        })
    }

    /// The buffer copies (slot 15), in call order, whether or not they come
    /// after the mark: a copy reads no bound state.
    pub fn copies(&self) -> impl Iterator<Item = copy::BufferCopy> + '_ {
        self.commands.iter().filter_map(|c| match *c {
            Command::CopyBuffer(copy) => Some(copy),
            _ => None,
        })
    }

    /// How many texture copies (slots 85 and 86) were recorded, whether or
    /// not they come after the mark.
    pub fn texture_copies(&self) -> usize {
        let copies = |c: &&Command| matches!(c, Command::CopyTexture { .. });
        self.commands.iter().filter(copies).count()
    }

    /// The query resolves (slot 30), in call order, whether or not they
    /// come after the mark: a resolve reads no bound state.
    pub fn resolves(&self) -> impl Iterator<Item = query::Resolve> + '_ {
        self.commands.iter().filter_map(|c| match *c {
            Command::ResolveQueries(resolve) => Some(resolve),
            _ => None,
        })
    }

    /// Each indirect mesh or compute dispatch as `(command index,
    /// arguments, offset)`, in call order, whether or not it comes after
    /// the mark: the queue finds its group counts either way.
    pub fn indirects(&self) -> impl Iterator<Item = (usize, u64, u64)> + '_ {
        let indirect = |(index, c): (usize, &Command)| match *c {
            Command::DispatchMeshIndirect {
                arguments, offset, ..
            }
            | Command::DispatchIndirect { arguments, offset } => Some((index, arguments, offset)),
            _ => None,
        };
        self.commands.iter().enumerate().filter_map(indirect)
    }

    /// Keeps where an execute found the indirect dispatches' group counts,
    /// by command index in call order, in place of the last execute's.
    pub fn set_arguments(&mut self, found: Vec<(usize, indirect::Argument)>) {
        self.arguments = found;
    }

    /// Where the last execute found the group counts of the indirect
    /// dispatch at command `index`, or `None` when it found none: the
    /// bytes are outside the buffer, or no execute looked.
    pub fn argument(&self, index: usize) -> Option<indirect::Argument> {
        let at = self
            .arguments
            .binary_search_by_key(&index, |&(i, _)| i)
            .ok()?;
        Some(self.arguments[at].1)
    }

    /// Keeps what an execute read of the compute root tables of the
    /// dispatches it logs, by command index in call order, in place of the
    /// last execute's.
    pub fn set_dispatch_tables(&mut self, read: Vec<(usize, Vec<table::TableRead>)>) {
        self.dispatch_tables = read;
    }

    /// What the last execute read of the compute root tables of the
    /// dispatch at command `index`, or `None` when it read none.
    pub fn dispatch_tables(&self, index: usize) -> Option<&[table::TableRead]> {
        let at = self
            .dispatch_tables
            .binary_search_by_key(&index, |(i, _)| *i)
            .ok()?;
        Some(&self.dispatch_tables[at].1)
    }

    /// How many barrier records (slot 146) are recorded, whether or not
    /// they come after the mark: replay applies a barrier either way.
    pub fn barriers(&self) -> u64 {
        let records = |c: &Command| match *c {
            Command::Barrier(span) => (span.len / barrier::TEXTURE_BARRIER_BYTES) as u64,
            _ => 0,
        };
        self.commands.iter().map(records).sum()
    }

    /// The bytes `span` names, or `None` when it reaches past the arena.
    pub fn bytes(&self, span: Span) -> Option<&[u8]> {
        self.arena
            .get(span.start..span.start.checked_add(span.len)?)
    }

    /// Empties the recording for the list's reset, keeping its capacity.
    pub fn clear(&mut self) {
        self.commands.clear();
        self.arena.clear();
        self.marks.clear();
        self.arguments.clear();
        self.programs.clear();
    }
}

/// The CBV/SRV/UAV heap slot 32 bound: its title address and bytes, its
/// descriptor count times their size at its creation
/// (docs/shader-draw-form.md §12.4 step 43). A launch row takes the
/// start's low half; a dispatch or a draw whose launch names the heap is
/// given the region at its start
/// ([`table_regions`](resolve::table_regions)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewHeap {
    /// The title address of its first descriptor.
    pub start: u64,
    /// The bytes of all its descriptors.
    pub bytes: u64,
}

/// A graphics root view slot 44 bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootView {
    /// The GPU virtual address, as the title gave it.
    pub address: u64,
    /// What the root signature makes it, `None` for unknown (see
    /// [`Command::GraphicsRootView`]).
    pub kind: Option<Descriptor>,
}

impl RootView {
    /// Whether replay can bind it: a constant buffer or shader resource
    /// view. A UAV is refused, because nothing writes title memory back
    /// yet, and so is a view of unknown kind.
    pub fn readable(&self) -> bool {
        matches!(self.kind, Some(Descriptor::Cbv | Descriptor::Srv))
    }
}

/// The state a list's commands have bound: the one fold, which replay uses
/// too. Spans name bytes in the recording that was folded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bound {
    /// The pipeline slot 25 bound.
    pub pipeline: Option<Pipeline>,
    /// Whether the last slot 25 call bound a mesh pipeline: one
    /// described ([`Pipeline::mesh`]), or one with no description
    /// ([`Command::MeshPipeline`]), with `pipeline` `None`.
    pub mesh: bool,
    /// Why the bound mesh pipeline has no description: `Some` after
    /// [`Command::MeshPipeline`], `None` after every other slot 25 bind.
    pub mesh_gap: Option<MeshGap>,
    /// The graphics root signature's id, bound by slot 34.
    pub graphics_root_signature: Option<u64>,
    /// The compute root signature's id, bound by slot 33.
    pub compute_root_signature: Option<u64>,
    /// The descriptor heaps' ids, bound by slot 32.
    pub descriptor_heaps: [Option<u64>; DESCRIPTOR_HEAPS_MAX],
    /// The CBV/SRV/UAV heap slot 32 bound, `None` when it bound none.
    pub view_heap: Option<ViewHeap>,
    /// Graphics root descriptor tables, by root parameter index.
    pub graphics_tables: BTreeMap<u32, u64>,
    /// Graphics root views slot 44 bound, by root parameter index. An
    /// index holds a table or a view.
    pub graphics_views: BTreeMap<u32, RootView>,
    /// Graphics root constants slot 40 set, by root parameter index: the
    /// last call's span, not the merged parameter. An index holds a table,
    /// a view or constants.
    pub graphics_constants: BTreeMap<u32, Span>,
    /// Compute root descriptor tables slot 35 bound, by root parameter
    /// index.
    pub compute_tables: BTreeMap<u32, u64>,
    /// Compute root constants slot 39 set, by root parameter index, as
    /// [`Bound::graphics_constants`] are. An index holds a table or
    /// constants.
    pub compute_constants: BTreeMap<u32, Span>,
    /// The compute pipeline the last slot 25 call bound
    /// ([`Command::ComputePipeline`]); `None` after any other bind.
    pub compute: Option<ComputePipeline>,
    /// The primitive topology slot 20 set.
    pub topology: Option<Topology>,
    /// Vertex buffer views, one [`VERTEX_BUFFER_VIEW_BYTES`] span each, by
    /// input slot.
    pub vertex_buffers: BTreeMap<u32, Span>,
    /// The index buffer slot 47 bound.
    pub index_buffer: Option<IndexBuffer>,
    /// The render and depth targets slot 50 bound.
    pub render_targets: RenderTargets,
    /// The viewports slot 21 set, 24 bytes each.
    pub viewports: Option<Span>,
    /// The scissor rectangles slot 22 set, 16 bytes each.
    pub scissors: Option<Span>,
    /// The blend factor slot 23 set, 16 bytes.
    pub blend_factor: Option<Span>,
    /// The stencil reference slot 24 set: 0, as a new D3D12 list's, until
    /// one is set.
    pub stencil_ref: u32,
    /// The depth bounds slot 70 set, as bits: `None`, a new D3D12 list's
    /// 0 to 1, until they are set.
    pub depth_bounds: Option<[u32; 2]>,
    /// The sample mask slot 142 set, when it is not all ones: `None`, all
    /// ones, until one is set. Only draws are refused under it: clears and
    /// dispatches rasterize no samples.
    pub sample_mask: Option<u64>,
}

impl Bound {
    /// The state `commands` bind, folded in call order.
    pub fn fold(commands: &[Command]) -> Bound {
        let mut bound = Bound::default();
        for &command in commands {
            bound.apply(command);
        }
        bound
    }

    /// The program number of the bound compute pipeline, `None` when the
    /// last slot 25 call bound none.
    pub fn compute_program(&self) -> Option<usize> {
        self.compute.map(|c| c.program)
    }

    /// Folds one command in. The last write of each piece of state wins.
    pub fn apply(&mut self, command: Command) {
        match command {
            Command::Viewports(span) => self.viewports = Some(span),
            Command::Scissors(span) => self.scissors = Some(span),
            Command::BlendFactor(span) => self.blend_factor = Some(span),
            Command::StencilRef(value) => self.stencil_ref = value,
            Command::DepthBounds(bounds) => self.depth_bounds = Some(bounds),
            Command::SampleMask(mask) => {
                self.sample_mask = (mask != SAMPLE_MASK_ALL).then_some(mask)
            }
            // A pipeline is graphics or compute, so a bind of one kind
            // unbinds the other.
            Command::Pipeline(pipeline) => {
                (self.pipeline, self.mesh) = (Some(pipeline), pipeline.mesh);
                (self.mesh_gap, self.compute) = (None, None);
            }
            Command::NoPipeline => {
                (self.pipeline, self.mesh, self.mesh_gap) = (None, false, None);
                self.compute = None;
            }
            Command::MeshPipeline(gap) => {
                (self.pipeline, self.mesh, self.mesh_gap) = (None, true, Some(gap));
                self.compute = None;
            }
            Command::ComputePipeline(compute) => {
                (self.pipeline, self.mesh, self.mesh_gap) = (None, false, None);
                self.compute = Some(compute);
            }
            Command::DescriptorHeaps { ids, view_heap } => {
                (self.descriptor_heaps, self.view_heap) = (ids, view_heap)
            }
            Command::Topology(topology) => self.topology = Some(topology),
            Command::NoTopology => self.topology = None,
            // D3D12: a different root signature leaves the old root
            // arguments undefined; the same one keeps them.
            Command::ComputeRootSignature(id) => {
                if self.compute_root_signature != Some(id) {
                    self.compute_tables.clear();
                    self.compute_constants.clear();
                }
                self.compute_root_signature = Some(id);
            }
            Command::GraphicsRootSignature(id) => {
                if self.graphics_root_signature != Some(id) {
                    self.graphics_tables.clear();
                    self.graphics_views.clear();
                    self.graphics_constants.clear();
                }
                self.graphics_root_signature = Some(id);
            }
            Command::ComputeRootTable { index, handle } => {
                self.compute_constants.remove(&index);
                self.compute_tables.insert(index, handle);
            }
            Command::ComputeRootConstants { index, values } => {
                self.compute_tables.remove(&index);
                self.compute_constants.insert(index, values);
            }
            // A root parameter is a table, a view or constants, so the last
            // bind at an index replaces the other kinds there.
            Command::GraphicsRootTable { index, handle } => {
                self.graphics_views.remove(&index);
                self.graphics_constants.remove(&index);
                self.graphics_tables.insert(index, handle);
            }
            Command::GraphicsRootView {
                index,
                address,
                kind,
            } => {
                self.graphics_tables.remove(&index);
                self.graphics_constants.remove(&index);
                self.graphics_views
                    .insert(index, RootView { address, kind });
            }
            // shortcut: a shorter later call replaces the whole span, where
            // D3D12 keeps the parameter's dwords past its count; a launch
            // that names more than the last call set is refused
            // (`Unresolved::RootConstants`) until the calls are merged.
            Command::GraphicsRootConstants { index, values } => {
                self.graphics_tables.remove(&index);
                self.graphics_views.remove(&index);
                self.graphics_constants.insert(index, values);
            }
            Command::VertexBuffers {
                start,
                count,
                views,
            } => self.bind_vertex_buffers(start, count, views),
            Command::IndexBuffer(buffer) => self.index_buffer = buffer,
            Command::RenderTargets(targets) => self.render_targets = targets,
            Command::ClearRenderTarget { .. }
            | Command::ClearDepthStencil { .. }
            | Command::WriteValue { .. }
            | Command::Barrier(_)
            | Command::BufferBarrier { .. }
            | Command::CopyBuffer(_)
            | Command::CopyTexture { .. }
            | Command::Timestamp { .. }
            | Command::Signal { .. }
            | Command::BeginQuery(_)
            | Command::EndQuery(_)
            | Command::ResolveQueries(_)
            | Command::Wait { .. }
            | Command::LostBarrier
            | Command::Draw { .. }
            | Command::DrawIndexed { .. }
            | Command::DrawIndirect { .. }
            | Command::Dispatch { .. }
            | Command::DispatchIndirect { .. }
            | Command::DispatchMesh { .. }
            | Command::DispatchMeshIndirect { .. } => {}
        }
    }

    /// Binds only the views that lie in both the span and the input slots,
    /// so a title's `count` never reads past its payload or loops past
    /// [`VERTEX_INPUT_SLOTS`]. The handler refuses a mismatch before it
    /// records; this keeps the fold bounded whatever it is given.
    fn bind_vertex_buffers(&mut self, start: u32, count: u32, views: Option<Span>) {
        let slots = start..start.saturating_add(count).min(VERTEX_INPUT_SLOTS);
        match views {
            Some(span) => {
                for (i, slot) in slots.enumerate() {
                    let Some(view) = span.element(i, VERTEX_BUFFER_VIEW_BYTES) else {
                        break;
                    };
                    self.vertex_buffers.insert(slot, view);
                }
            }
            None => self.vertex_buffers.retain(|slot, _| !slots.contains(slot)),
        }
    }
}

/// Why a draw cannot be made from the bound state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// No pipeline is bound.
    NoPipeline,
    /// No graphics root signature is bound.
    NoRootSignature,
    /// The bound pipeline holds state the host does not carry (§9.6).
    StateNotCarried,
    /// No render target and no depth target is bound.
    NoTargets,
    /// An indexed draw's negative base vertex: the fetch's buffer would
    /// start before the view (§4).
    BaseVertex(i32),
    /// A start instance other than 0 (§4): a title shader may read it from
    /// a user SGPR the host does not fill.
    StartInstance(u32),
    /// A depth target bound under a pipeline that tests depth or stencil
    /// but names no depth format ([`Pipeline::depth_unnamed`]): the host
    /// pipeline does not test it, where the console may.
    DepthTargetUnnamed,
    /// A sample mask that is not all ones ([`Command::SampleMask`]): the
    /// host pipeline masks no sample, and what the console's bits mask is
    /// not read.
    SampleMask(u64),
}

impl Refusal {
    /// How many kinds of refusal there are, payloads aside.
    pub const KINDS: usize = 8;

    /// This refusal's kind, payload aside, below [`Refusal::KINDS`].
    pub fn kind(&self) -> usize {
        match self {
            Refusal::NoPipeline => 0,
            Refusal::NoRootSignature => 1,
            Refusal::StateNotCarried => 2,
            Refusal::NoTargets => 3,
            Refusal::BaseVertex(_) => 4,
            Refusal::StartInstance(_) => 5,
            Refusal::DepthTargetUnnamed => 6,
            Refusal::SampleMask(_) => 7,
        }
    }

    /// Each kind's short name, in [`Refusal::kind`] order.
    pub const NAMES: [&'static str; Refusal::KINDS] = [
        "no pipeline",
        "no root signature",
        "state not carried",
        "no targets",
        "base vertex",
        "start instance",
        "depth target unnamed",
        "sample mask",
    ];
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::NoPipeline => write!(f, "no pipeline is bound"),
            Refusal::NoRootSignature => write!(f, "no graphics root signature is bound"),
            Refusal::StateNotCarried => {
                write!(f, "the pipeline holds state the host does not carry")
            }
            Refusal::NoTargets => write!(f, "no render or depth target is bound"),
            Refusal::BaseVertex(v) => write!(f, "base vertex {v}, below 0"),
            Refusal::StartInstance(i) => write!(f, "start instance {i}, not 0"),
            Refusal::DepthTargetUnnamed => {
                write!(f, "a depth target under a pipeline naming no depth format")
            }
            Refusal::SampleMask(mask) => write!(f, "sample mask {mask:#x}, not all ones"),
        }
    }
}

/// Why a draw from `start_instance` cannot be made with `bound`, or `None`
/// when it can. The vertex count, the start vertex and the instances refuse
/// nothing: the console's vertex and instance indices leave the start out,
/// and the fetch's buffer starts at the start vertex (§4).
pub fn draw_refusal(bound: &Bound, start_instance: u32) -> Option<Refusal> {
    let Some(pipeline) = bound.pipeline else {
        return Some(Refusal::NoPipeline);
    };
    let targets = &bound.render_targets;
    if bound.graphics_root_signature.is_none() {
        Some(Refusal::NoRootSignature)
    } else if !pipeline.state_carried {
        Some(Refusal::StateNotCarried)
    } else if targets.count == 0 && targets.depth.is_none() {
        Some(Refusal::NoTargets)
    } else if pipeline.depth_unnamed && targets.depth.is_some() {
        Some(Refusal::DepthTargetUnnamed)
    } else if start_instance != 0 {
        Some(Refusal::StartInstance(start_instance))
    } else {
        bound.sample_mask.map(Refusal::SampleMask)
    }
}

/// Why an indexed draw from `base_vertex` cannot be made with `bound`, or
/// `None` when the bound state can make it; the index buffer is replay's
/// to check. The rules are [`draw_refusal`]'s, then a negative base vertex.
pub fn indexed_draw_refusal(
    bound: &Bound,
    base_vertex: i32,
    start_instance: u32,
) -> Option<Refusal> {
    match draw_refusal(bound, start_instance) {
        None if base_vertex < 0 => Some(Refusal::BaseVertex(base_vertex)),
        why => why,
    }
}

/// The little-endian u64 at `at` in `bytes`, which callers size to hold it.
pub fn u64_at(bytes: &[u8], at: usize) -> u64 {
    bytes
        .get(at..at + std::mem::size_of::<u64>())
        .and_then(|b| b.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

/// The little-endian u32 at `at` in `bytes`, which callers size to hold it.
pub fn u32_at(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + WORD_BYTES)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

/// What the tests of this module's children share.
#[cfg(test)]
mod fixtures {
    use super::{Command, ComputeForm, ComputePipeline, Pipeline};

    /// A bind of compute program `program`, which has an entry.
    pub fn compute(program: usize) -> Command {
        Command::ComputePipeline(ComputePipeline {
            program,
            form: ComputeForm::Waves,
            writes: crate::list::ProgramWrites::Unknown,
            view_heap: false,
        })
    }

    /// The mesh pipeline of description `description`, of the
    /// `topology_type`.
    pub fn mesh_pipeline(description: usize, topology_type: u32) -> Command {
        Command::Pipeline(Pipeline {
            description,
            state_carried: true,
            topology_type,
            plan_changed: None,
            mesh: true,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        })
    }

    /// `values` as little-endian payload bytes, `bytes` turning each.
    pub fn le<T: Copy, const N: usize>(values: &[T], bytes: fn(T) -> [u8; N]) -> Vec<u8> {
        values.iter().flat_map(|&v| bytes(v)).collect()
    }

    /// An indexed draw of one instance, as the title's one call site makes
    /// it, from `base_vertex` and `start_instance`.
    pub fn indexed(base_vertex: i32, start_instance: u32) -> Command {
        Command::DrawIndexed {
            indices: 6,
            instances: 1,
            start_index: 8,
            base_vertex,
            start_instance,
        }
    }

    /// A small linear congruential generator (Knuth's MMIX constants):
    /// a fixed, repeatable sequence with no dependency.
    pub struct Steps(pub u64);

    impl Steps {
        const MULTIPLIER: u64 = 6_364_136_223_846_793_005;
        const INCREMENT: u64 = 1_442_695_040_888_963_407;

        /// The next step, below `bound`.
        pub fn below(&mut self, bound: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(Self::MULTIPLIER)
                .wrapping_add(Self::INCREMENT);
            (self.0 >> 33) % bound
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{compute, indexed};
    use super::*;

    const PIPELINE: Pipeline = Pipeline {
        description: 3,
        state_carried: true,
        topology_type: anaconda_pipeline::TOPOLOGY_TRIANGLE,
        plan_changed: None,
        mesh: false,
        depth_unnamed: false,
        rectangle_cull_ignored: false,
    };
    const TARGET: u64 = 0x100;
    const DEPTH: u64 = 0x200;

    #[test]
    fn a_compute_pipeline_gives_each_table_its_own_write_slots() {
        let mut write_slots = WriteSlots::default();
        write_slots[0] = SlotMask(0x2);
        write_slots[WRITE_SLOT_TABLES - 1] = SlotMask(0x10);
        write_slots[WRITE_SLOTS_HEAP] = SlotMask(0x4);
        let Command::ComputePipeline(pipeline) = compute(1) else {
            unreachable!("a compute pipeline")
        };
        let mut r = Recording::new();
        r.set_program_slots(
            1,
            ProgramSlots {
                write_slots,
                ..ProgramSlots::default()
            },
        );
        let slots = r.program_slots(1).copied();
        let of = |pipeline: &ComputePipeline, index| pipeline.write_slots_of(slots.as_ref(), index);
        assert_eq!(of(&pipeline, 0), SlotMask(0x2));
        assert_eq!(of(&pipeline, 1), SlotMask::NONE, "no store through it");
        assert_eq!(of(&pipeline, WRITE_SLOT_TABLES as u32 - 1), SlotMask(0x10));
        assert_eq!(of(&pipeline, table::VIEW_HEAP_INDEX), SlotMask(0x4));
        // Past those kept, writes not known: every slot, which never names
        // too little.
        assert_eq!(pipeline.writes, ProgramWrites::Unknown);
        assert_eq!(of(&pipeline, WRITE_SLOT_TABLES as u32), SlotMask::ALL);
        assert_eq!(of(&pipeline, 63), SlotMask::ALL);
        // Past those kept, writes named: no store goes through them.
        for writes in [ProgramWrites::Named, ProgramWrites::Partly] {
            let pipeline = ComputePipeline { writes, ..pipeline };
            assert_eq!(of(&pipeline, WRITE_SLOT_TABLES as u32), SlotMask::NONE);
            assert_eq!(of(&pipeline, 63), SlotMask::NONE);
            // No entry for its program: every slot of a table kept.
            assert_eq!(pipeline.write_slots_of(None, 0), SlotMask::ALL);
            let heap = pipeline.write_slots_of(None, table::VIEW_HEAP_INDEX);
            assert_eq!(heap, SlotMask::ALL);
        }
        // A reset forgets it.
        r.clear();
        assert_eq!(r.program_slots(1), None);
    }

    /// The api's program-keyed slots ride on the recording, not in the
    /// bind: a [`Command`] is no bigger than before (96 bytes when the bind
    /// held its write slots).
    #[test]
    fn a_command_does_not_grow_with_a_program_s_slots() {
        const COMMAND_BYTES_BEFORE: usize = 96;
        assert!(std::mem::size_of::<Command>() <= COMMAND_BYTES_BEFORE);
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn one_target(recording: &mut Recording) -> RenderTargets {
        RenderTargets {
            count: 1,
            handles: Some(recording.copy(&TARGET.to_le_bytes()).unwrap()),
            single_range: false,
            depth: None,
            views: None,
            depth_view: None,
        }
    }

    #[test]
    fn the_last_write_wins() {
        let mut r = Recording::new();
        let first = r.copy(&f32_bytes(&[0.0, 0.0, 8.0, 8.0, 0.0, 1.0])).unwrap();
        let second = r.copy(&f32_bytes(&[1.0, 1.0, 4.0, 4.0, 0.0, 1.0])).unwrap();
        r.push(Command::Viewports(first));
        r.push(Command::Pipeline(PIPELINE));
        r.push(Command::Viewports(second));
        let other = Pipeline {
            description: 9,
            ..PIPELINE
        };
        r.push(Command::Pipeline(other));
        r.push(Command::ComputeRootSignature(1));
        r.push(Command::ComputeRootSignature(2));
        r.push(Command::DescriptorHeaps {
            ids: [Some(5), Some(6)],
            view_heap: Some(ViewHeap {
                start: 0x5000,
                bytes: 0x100,
            }),
        });
        r.push(Command::DescriptorHeaps {
            ids: [Some(7), None],
            view_heap: None,
        });
        let bound = Bound::fold(r.commands());
        assert_eq!(bound.viewports, Some(second));
        assert_eq!(bound.pipeline, Some(other));
        assert_eq!(bound.compute_root_signature, Some(2));
        assert_eq!(r.compute_root_signature(), Some(2));
        assert_eq!(bound.stencil_ref, 0, "a new list's");
        r.push(Command::StencilRef(0xff));
        assert_eq!(Bound::fold(r.commands()).stencil_ref, 0xff);
        assert_eq!(bound.depth_bounds, None, "a new list's");
        assert_eq!(bound.sample_mask, None, "a new list's: all ones");
        r.push(Command::SampleMask(0xffff));
        assert_eq!(Bound::fold(r.commands()).sample_mask, Some(0xffff));
        r.push(Command::SampleMask(SAMPLE_MASK_ALL));
        assert_eq!(Bound::fold(r.commands()).sample_mask, None);
        r.push(Command::DepthBounds([0, 0x3f80_0000]));
        assert_eq!(
            Bound::fold(r.commands()).depth_bounds,
            Some([0, 0x3f80_0000])
        );
        assert_eq!(bound.descriptor_heaps, [Some(7), None]);
        assert_eq!(bound.view_heap, None, "the last call's heaps hold none");
        assert_eq!(
            r.bytes(second),
            Some(&f32_bytes(&[1.0, 1.0, 4.0, 4.0, 0.0, 1.0])[..])
        );
    }

    #[test]
    fn indirect_dispatches_and_their_arguments_are_kept_by_command_index() {
        let mesh = |arguments, offset| Command::DispatchMeshIndirect {
            arguments,
            offset,
            buffer: arguments,
        };
        let found = |at| indirect::Argument {
            at,
            buffer: at,
            writer: indirect::Writer::Cpu,
        };
        let mut r = Recording::new();
        r.push(Command::DispatchMesh { x: 1, y: 1, z: 1 });
        r.push(mesh(0x1000, 0x40));
        r.push(Command::NoPipeline);
        r.mark(129);
        r.push(Command::DispatchIndirect {
            arguments: 0x2000,
            offset: 0,
        });
        let listed: Vec<_> = r.indirects().collect();
        assert_eq!(
            listed,
            [(1, 0x1000, 0x40), (3, 0x2000, 0)],
            "mesh and compute, after a mark too"
        );
        assert_eq!(r.argument(1), None, "no execute looked");
        r.set_arguments(vec![(1, found(0x1040)), (3, found(0x2000))]);
        assert_eq!(r.argument(1), Some(found(0x1040)));
        assert_eq!(r.argument(3), Some(found(0x2000)));
        assert_eq!(r.argument(0), None, "a direct dispatch");
        assert_eq!(r.argument(2), None);
        // A later execute's find replaces the last.
        r.set_arguments(vec![(3, found(0x3000))]);
        assert_eq!(r.argument(1), None);
        assert_eq!(r.argument(3), Some(found(0x3000)));
        r.clear();
        assert_eq!(r.argument(3), None, "the reset drops the find");
        assert_eq!(r.indirects().count(), 0);
    }

    #[test]
    fn a_recording_keeps_the_first_mark_of_each_slot_in_call_order() {
        let mut r = Recording::new();
        r.push(Command::NoPipeline);
        r.mark(61);
        r.push(Command::NoPipeline);
        r.mark(61);
        r.mark(28);
        r.push(Command::NoPipeline);
        let before = |index| r.marks_before(index).collect::<Vec<_>>();
        assert_eq!(before(0), []);
        assert_eq!((before(1), r.marked_before(1)), (vec![61], Some(61)));
        assert_eq!(before(2), [61, 28], "61's first mark, then 28's");
        assert_eq!(r.marked_before(2), Some(61), "the first");
        r.clear();
        assert_eq!(r.marks_before(usize::MAX).count(), 0);
    }

    #[test]
    fn a_value_write_binds_nothing_and_is_not_work() {
        let mut r = Recording::new();
        r.push(Command::Pipeline(PIPELINE));
        let before = Bound::fold(r.commands());
        r.push(Command::WriteValue {
            address: 0x1000,
            value: 7,
        });
        assert_eq!(Bound::fold(r.commands()), before);
        assert_eq!(r.work(), 0);
    }

    #[test]
    fn a_barrier_binds_nothing_is_not_work_and_counts_its_records() {
        let (mut r, bound) = drawable();
        let one = r.copy(&[0; barrier::TEXTURE_BARRIER_BYTES]).unwrap();
        let two = r.copy(&[0; 2 * barrier::TEXTURE_BARRIER_BYTES]).unwrap();
        let mut after = bound.clone();
        after.apply(Command::Barrier(one));
        assert_eq!(after, bound);
        r.mark(70);
        r.push(Command::Barrier(one));
        r.push(Command::Barrier(two));
        assert_eq!(r.work(), 0);
        assert_eq!(r.barriers(), 3, "marked or not");
        r.clear();
        assert_eq!(r.barriers(), 0);
    }

    #[test]
    fn writes_come_in_call_order_marked_or_not() {
        let mut r = Recording::new();
        r.push(Command::WriteValue {
            address: 0x1000,
            value: 1,
        });
        r.push(Command::Pipeline(PIPELINE));
        r.mark(70);
        r.push(Command::WriteValue {
            address: 0x1004,
            value: 2,
        });
        assert_eq!(r.writes().collect::<Vec<_>>(), [(0x1000, 1), (0x1004, 2)]);
        r.clear();
        assert_eq!(r.writes().count(), 0);
    }

    #[test]
    fn tables_are_kept_by_index_until_the_root_signature_changes() {
        let mut bound = Bound::default();
        bound.apply(Command::GraphicsRootSignature(1));
        bound.apply(Command::GraphicsRootTable {
            index: 0,
            handle: 10,
        });
        bound.apply(Command::GraphicsRootTable {
            index: 1,
            handle: 11,
        });
        bound.apply(Command::GraphicsRootTable {
            index: 0,
            handle: 12,
        });
        assert_eq!(bound.graphics_tables, BTreeMap::from([(0, 12), (1, 11)]));
        bound.apply(Command::GraphicsRootSignature(1));
        assert_eq!(
            bound.graphics_tables.len(),
            2,
            "the same signature keeps them"
        );
        bound.apply(Command::GraphicsRootSignature(2));
        assert!(
            bound.graphics_tables.is_empty(),
            "a new signature drops them"
        );
        assert_eq!(bound.graphics_root_signature, Some(2));
    }

    #[test]
    fn compute_tables_are_kept_until_the_compute_root_signature_changes() {
        let mut bound = Bound::default();
        bound.apply(Command::ComputeRootSignature(1));
        for (index, handle) in [(0, 10), (1, 11), (0, 12)] {
            bound.apply(Command::ComputeRootTable { index, handle });
        }
        assert_eq!(bound.compute_tables, BTreeMap::from([(0, 12), (1, 11)]));
        assert!(bound.graphics_tables.is_empty(), "not the graphics tables");
        bound.apply(Command::ComputeRootSignature(1));
        assert_eq!(bound.compute_tables.len(), 2, "the same signature keeps");
        bound.apply(Command::GraphicsRootSignature(2));
        assert_eq!(bound.compute_tables.len(), 2, "the graphics one too");
        bound.apply(Command::ComputeRootSignature(2));
        assert!(bound.compute_tables.is_empty(), "a new signature drops");
    }

    #[test]
    fn a_root_index_holds_the_last_table_or_view_bound_there() {
        let mut bound = Bound::default();
        bound.apply(Command::GraphicsRootSignature(1));
        let (srv, cbv) = (Some(Descriptor::Srv), Some(Descriptor::Cbv));
        let view = |index, address, kind| Command::GraphicsRootView {
            index,
            address,
            kind,
        };
        let table = |index, handle| Command::GraphicsRootTable { index, handle };
        let held = |address, kind| RootView { address, kind };
        bound.apply(view(0, 0x1000, None));
        bound.apply(view(1, 0x2000, cbv));
        bound.apply(view(0, 0x3000, srv));
        assert_eq!(
            bound.graphics_views,
            BTreeMap::from([(0, held(0x3000, srv)), (1, held(0x2000, cbv))]),
            "the last view at an index, with its kind"
        );
        bound.apply(table(1, 0x40));
        assert_eq!(
            bound.graphics_views,
            BTreeMap::from([(0, held(0x3000, srv))])
        );
        assert_eq!(bound.graphics_tables, BTreeMap::from([(1, 0x40)]));
        bound.apply(view(1, 0x5000, None));
        assert!(bound.graphics_tables.is_empty());
        bound.apply(Command::GraphicsRootSignature(1));
        assert_eq!(bound.graphics_views.len(), 2, "the same signature keeps");
        bound.apply(Command::GraphicsRootSignature(2));
        assert!(bound.graphics_views.is_empty(), "a new signature drops");
    }

    #[test]
    fn root_constants_hold_their_index_until_the_root_signature_changes() {
        let mut r = Recording::new();
        assert_eq!(r.graphics_root_signature(), None);
        r.push(Command::GraphicsRootSignature(1));
        r.push(Command::ComputeRootSignature(7));
        r.push(Command::GraphicsRootSignature(2));
        r.push(Command::ComputeRootSignature(8));
        assert_eq!(
            r.graphics_root_signature(),
            Some(2),
            "the last graphics one"
        );
        let values = r.copy(&[0; 2 * ROOT_CONSTANT_BYTES]).unwrap();
        let constants = Command::GraphicsRootConstants { index: 1, values };
        let mut bound = Bound::default();
        bound.apply(Command::GraphicsRootSignature(1));
        bound.apply(Command::GraphicsRootView {
            index: 1,
            address: 0x1000,
            kind: None,
        });
        bound.apply(Command::GraphicsRootTable {
            index: 0,
            handle: 0x40,
        });
        bound.apply(constants);
        assert!(bound.graphics_views.is_empty(), "constants replace a view");
        assert_eq!(bound.graphics_constants, BTreeMap::from([(1, values)]));
        assert_eq!(bound.graphics_tables.len(), 1, "not at another index");
        for replace in [
            Command::GraphicsRootTable {
                index: 1,
                handle: 0x40,
            },
            Command::GraphicsRootView {
                index: 1,
                address: 0x2000,
                kind: None,
            },
        ] {
            let mut after = bound.clone();
            after.apply(replace);
            assert!(after.graphics_constants.is_empty(), "{replace:?}");
        }
        bound.apply(Command::GraphicsRootSignature(1));
        assert_eq!(
            bound.graphics_constants.len(),
            1,
            "the same signature keeps"
        );
        bound.apply(Command::GraphicsRootSignature(2));
        assert!(bound.graphics_constants.is_empty(), "a new signature drops");
    }

    #[test]
    fn only_the_proven_topologies_are_named_and_the_last_wins() {
        assert_eq!(
            Topology::of(Topology::TRIANGLE_STRIP_VALUE),
            Some(Topology::TriangleStrip)
        );
        assert_eq!(
            Topology::of(Topology::TRIANGLE_LIST_VALUE),
            Some(Topology::TriangleList)
        );
        assert_eq!(
            Topology::of(Topology::RECTANGLE_LIST_VALUE),
            Some(Topology::RectangleList)
        );
        for value in [0, 1, 2, 3, 6, 0x10, 0x12, 0x13, 0x21, 0x104, u32::MAX] {
            assert_eq!(Topology::of(value), None, "{value:#x}");
        }
        let mut bound = Bound::default();
        assert_eq!(bound.topology, None);
        bound.apply(Command::Topology(Topology::TriangleList));
        bound.apply(Command::Topology(Topology::RectangleList));
        assert_eq!(bound.topology, Some(Topology::RectangleList));
        // A value that was not served unsets it.
        bound.apply(Command::NoTopology);
        assert_eq!(bound.topology, None);
    }

    #[test]
    fn a_dispatch_binds_nothing_and_is_work() {
        let (mut r, bound) = drawable();
        let dispatch = Command::Dispatch { x: 3, y: 2, z: 1 };
        let mut after = bound.clone();
        after.apply(dispatch);
        assert_eq!(after, bound);
        assert_eq!(r.work(), 0, "binds and a clear are not work");
        r.push(dispatch);
        r.push(Command::Draw {
            vertices: 3,
            instances: 1,
            start_vertex: 0,
            start_instance: 0,
        });
        r.push(dispatch);
        r.push(indexed(0, 0));
        assert_eq!(r.work(), 4);
        let indirect = Command::DispatchIndirect {
            arguments: 0x1000,
            offset: 0,
        };
        after.apply(indirect);
        assert_eq!(after, bound);
        r.push(indirect);
        assert_eq!(r.work(), 5);
        r.clear();
        assert_eq!(r.work(), 0);
    }

    #[test]
    fn vertex_buffers_bind_and_unbind_by_slot() {
        let mut r = Recording::new();
        let views = r.copy(&[0; 3 * VERTEX_BUFFER_VIEW_BYTES]).unwrap();
        let mut bound = Bound::default();
        bound.apply(Command::VertexBuffers {
            start: 2,
            count: 3,
            views: Some(views),
        });
        let slots: Vec<_> = bound.vertex_buffers.keys().copied().collect();
        assert_eq!(slots, [2, 3, 4]);
        let last = bound.vertex_buffers[&4];
        assert_eq!(
            last,
            Span {
                start: 2 * VERTEX_BUFFER_VIEW_BYTES,
                len: VERTEX_BUFFER_VIEW_BYTES
            }
        );
        assert!(r.bytes(last).is_some());
        bound.apply(Command::VertexBuffers {
            start: 3,
            count: u32::MAX,
            views: None,
        });
        let slots: Vec<_> = bound.vertex_buffers.keys().copied().collect();
        assert_eq!(slots, [2]);
    }

    #[test]
    fn vertex_buffers_bind_only_views_in_the_span() {
        let mut r = Recording::new();
        let one = r.copy(&[1; VERTEX_BUFFER_VIEW_BYTES]).unwrap();
        let neighbour = r.copy(&[2; 4 * VERTEX_BUFFER_VIEW_BYTES]).unwrap();
        let mut bound = Bound::default();
        bound.apply(Command::VertexBuffers {
            start: 0,
            count: 3,
            views: Some(one),
        });
        assert_eq!(
            bound.vertex_buffers,
            BTreeMap::from([(0, one)]),
            "slots 1 and 2 do not reach the neighbouring payload"
        );
        assert_eq!(r.bytes(neighbour).map(<[u8]>::len), Some(64));
    }

    #[test]
    fn vertex_buffers_stop_at_the_input_slots() {
        let mut r = Recording::new();
        let views = r.copy(&[0; 40 * VERTEX_BUFFER_VIEW_BYTES]).unwrap();
        let mut bound = Bound::default();
        bound.apply(Command::VertexBuffers {
            start: 0,
            count: u32::MAX,
            views: Some(views),
        });
        assert_eq!(bound.vertex_buffers.len(), VERTEX_INPUT_SLOTS as usize);
        bound.apply(Command::VertexBuffers {
            start: u32::MAX,
            count: u32::MAX,
            views: Some(views),
        });
        assert_eq!(bound.vertex_buffers.len(), VERTEX_INPUT_SLOTS as usize);
    }

    /// A view's 16 bytes: address, size, format.
    fn index_view(address: u64, size: u32, format: u32) -> Vec<u8> {
        let mut view = address.to_le_bytes().to_vec();
        view.extend(size.to_le_bytes());
        view.extend(format.to_le_bytes());
        view
    }

    #[test]
    fn an_index_buffer_view_is_taken_for_r16_and_a_size_only() {
        let r16 = IndexBuffer::of_view(&index_view(0x1000, 0x60, 0x39));
        assert_eq!(
            r16,
            Some(IndexBuffer {
                address: 0x1000,
                size: 0x60,
                format: IndexFormat::R16
            })
        );
        assert_eq!(IndexFormat::R32.value(), 0x2a);
        assert_eq!(IndexFormat::R16.value(), 0x39);
        // R32 has no logged call yet, so it is not served.
        for format in [0, 0x29, 0x2a, 0x2b, 0x38, 0x3a, 0x3e, u32::MAX] {
            assert_eq!(
                IndexBuffer::of_view(&index_view(0x1000, 0x60, format)),
                None,
                "{format:#x}"
            );
        }
        assert_eq!(IndexBuffer::of_view(&index_view(0x1000, 0, 0x39)), None);
        let view = index_view(0x1000, 0x60, 0x39);
        assert_eq!(IndexBuffer::of_view(&view[..15]), None);
        assert_eq!(IndexBuffer::of_view(&[view, vec![0]].concat()), None);
    }

    #[test]
    fn an_index_buffer_holds_indices_up_to_its_size() {
        let r16 = IndexBuffer {
            address: 0x1000,
            size: 12,
            format: IndexFormat::R16,
        };
        assert!(r16.holds(0, 6));
        assert!(r16.holds(2, 4));
        assert!(r16.holds(6, 0));
        assert!(!r16.holds(0, 7));
        assert!(!r16.holds(1, 6));
        assert!(!r16.holds(u32::MAX, u32::MAX), "no overflow");
        let r32 = IndexBuffer {
            format: IndexFormat::R32,
            ..r16
        };
        assert!(r32.holds(1, 2));
        assert!(!r32.holds(1, 3));
    }

    #[test]
    fn an_index_buffer_is_bound_and_a_null_view_unbinds_it() {
        let buffer = IndexBuffer {
            address: 0x1000,
            size: 0x60,
            format: IndexFormat::R16,
        };
        let mut bound = Bound::default();
        bound.apply(Command::IndexBuffer(Some(buffer)));
        assert_eq!(bound.index_buffer, Some(buffer));
        bound.apply(Command::GraphicsRootSignature(2));
        assert_eq!(bound.index_buffer, Some(buffer), "not root state");
        bound.apply(Command::IndexBuffer(None));
        assert_eq!(bound.index_buffer, None);
    }

    #[test]
    fn an_element_outside_its_span_is_none() {
        let span = Span { start: 8, len: 32 };
        assert_eq!(span.element(1, 16), Some(Span { start: 24, len: 16 }));
        assert_eq!(span.element(2, 16), None);
        assert_eq!(span.element(usize::MAX, 16), None);
        let far = Span {
            start: usize::MAX - 4,
            len: 32,
        };
        assert_eq!(far.element(1, 16), None);
    }

    #[test]
    fn a_clear_binds_nothing() {
        let mut r = Recording::new();
        let color = r.copy(&f32_bytes(&[0.0; 4])).unwrap();
        let mut bound = Bound::default();
        bound.apply(Command::ClearRenderTarget {
            handle: TARGET,
            color,
            rects: r.copy(&[]).unwrap(),
            view: Span::default(),
        });
        assert_eq!(bound, Bound::default());
    }

    #[test]
    fn a_draw_binds_nothing() {
        let (_, bound) = drawable();
        let mut after = bound.clone();
        after.apply(Command::Draw {
            vertices: 6,
            instances: 2,
            start_vertex: 4,
            start_instance: 5,
        });
        after.apply(indexed(0, 0));
        assert_eq!(after, bound);
    }

    #[test]
    fn an_indexed_draw_is_refused_by_the_draw_rules_and_its_base_vertex() {
        let (_, bound) = drawable();
        assert_eq!(indexed_draw_refusal(&bound, 0, 0), None);
        assert_eq!(indexed_draw_refusal(&bound, 5, 0), None);
        assert_eq!(
            indexed_draw_refusal(&bound, -3, 0),
            Some(Refusal::BaseVertex(-3))
        );
        assert_eq!(
            indexed_draw_refusal(&bound, -3, 1),
            Some(Refusal::StartInstance(1)),
            "the start instance is named first"
        );
        let without_pipeline = Bound {
            pipeline: None,
            ..bound
        };
        assert_eq!(
            indexed_draw_refusal(&without_pipeline, -5, 0),
            Some(Refusal::NoPipeline)
        );
        assert_eq!(
            Refusal::BaseVertex(-3).to_string(),
            "base vertex -3, below 0"
        );
    }

    #[test]
    fn clear_empties_and_keeps_capacity() {
        let mut r = Recording::new();
        let span = r.copy(&[1; 64]).unwrap();
        r.push(Command::BlendFactor(span));
        let (commands, arena) = (r.commands.capacity(), r.arena.capacity());
        r.clear();
        assert!(r.commands().is_empty());
        assert_eq!(r.bytes(span), None, "old spans name nothing");
        assert_eq!(
            (r.commands.capacity(), r.arena.capacity()),
            (commands, arena)
        );
        assert_eq!(r.copy(&[2; 4]).unwrap(), Span { start: 0, len: 4 });
    }

    #[test]
    fn spans_are_bounded_and_the_cap_refuses_whole_copies() {
        let mut r = Recording::new();
        let a = r.copy(&[1, 2, 3]).unwrap();
        let b = r.copy(&[4, 5]).unwrap();
        assert_eq!(b, Span { start: 3, len: 2 });
        assert_eq!(r.bytes(a), Some(&[1, 2, 3][..]));
        assert_eq!(r.bytes(b), Some(&[4, 5][..]));
        assert_eq!(r.bytes(Span { start: 4, len: 2 }), None);
        assert_eq!(
            r.bytes(Span {
                start: usize::MAX,
                len: 2
            }),
            None
        );
        let rest = vec![0; ARENA_BYTES_MAX - 5];
        r.copy(&rest).unwrap();
        assert_eq!(
            r.copy(&[9]),
            Err(ArenaFull {
                needed: 1,
                used: ARENA_BYTES_MAX
            })
        );
        assert_eq!(
            r.copy(&[]),
            Ok(Span {
                start: ARENA_BYTES_MAX,
                len: 0
            })
        );
        assert_eq!(
            r.arena.len(),
            ARENA_BYTES_MAX,
            "a refused copy writes nothing"
        );
    }

    #[test]
    fn a_copy_past_the_cap_is_refused_whole() {
        let mut r = Recording::new();
        let too_big = vec![0; ARENA_BYTES_MAX + 1];
        assert_eq!(
            r.copy(&too_big),
            Err(ArenaFull {
                needed: ARENA_BYTES_MAX + 1,
                used: 0
            })
        );
        assert!(r.arena.is_empty());
    }

    /// The state of a drawable list, the way a frame's list binds it.
    fn drawable() -> (Recording, Bound) {
        let mut r = Recording::new();
        r.push(Command::DescriptorHeaps {
            ids: [Some(1), Some(2)],
            view_heap: Some(ViewHeap {
                start: 0x1000,
                bytes: 0x100,
            }),
        });
        let viewport = r
            .copy(&f32_bytes(&[0.0, 0.0, 64.0, 32.0, 0.0, 1.0]))
            .unwrap();
        r.push(Command::Viewports(viewport));
        let scissor: Vec<u8> = [0i32, 0, 64, 32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let scissor = r.copy(&scissor).unwrap();
        r.push(Command::Scissors(scissor));
        let blend = r.copy(&f32_bytes(&[1.0; 4])).unwrap();
        r.push(Command::BlendFactor(blend));
        let clear = r.copy(&f32_bytes(&[0.0; 4])).unwrap();
        let rects = r.copy(&[]).unwrap();
        r.push(Command::ClearRenderTarget {
            handle: TARGET,
            color: clear,
            rects,
            view: Span::default(),
        });
        r.push(Command::Pipeline(PIPELINE));
        r.push(Command::GraphicsRootSignature(4));
        let views = r.copy(&[0; VERTEX_BUFFER_VIEW_BYTES]).unwrap();
        r.push(Command::VertexBuffers {
            start: 0,
            count: 1,
            views: Some(views),
        });
        let targets = one_target(&mut r);
        r.push(Command::RenderTargets(RenderTargets {
            depth: Some(DEPTH),
            ..targets
        }));
        r.push(Command::GraphicsRootTable {
            index: 0,
            handle: 0x40,
        });
        let bound = Bound::fold(r.commands());
        (r, bound)
    }

    #[test]
    fn a_compute_pipeline_unbinds_the_graphics_one_and_the_reverse() {
        let (_, mut bound) = drawable();
        bound.apply(Command::MeshPipeline(MeshGap::NoPixelShader));
        bound.apply(compute(7));
        assert_eq!(bound.compute_program(), Some(7));
        assert!(bound.pipeline.is_none() && !bound.mesh, "graphics unbound");
        assert_eq!(draw_refusal(&bound, 0), Some(Refusal::NoPipeline));
        bound.apply(Command::Pipeline(PIPELINE));
        assert_eq!(bound.compute_program(), None, "a graphics bind unbinds");
        assert_eq!(draw_refusal(&bound, 0), None);
        for unbind in [
            Command::NoPipeline,
            Command::MeshPipeline(MeshGap::EntriesRefused),
        ] {
            bound.apply(compute(8));
            bound.apply(unbind);
            assert_eq!(bound.compute_program(), None, "{unbind:?} unbinds");
        }
    }

    #[test]
    fn a_compute_root_index_holds_the_last_table_or_constants_set_there() {
        let mut bound = Bound::default();
        bound.apply(Command::ComputeRootSignature(1));
        let values = Span { start: 0, len: 8 };
        bound.apply(Command::ComputeRootTable {
            index: 0,
            handle: 10,
        });
        bound.apply(Command::ComputeRootConstants { index: 0, values });
        bound.apply(Command::ComputeRootTable {
            index: 1,
            handle: 11,
        });
        assert_eq!(bound.compute_constants, BTreeMap::from([(0, values)]));
        assert_eq!(bound.compute_tables, BTreeMap::from([(1, 11)]));
        bound.apply(Command::ComputeRootTable {
            index: 0,
            handle: 12,
        });
        assert!(bound.compute_constants.is_empty(), "a table replaces");
        bound.apply(Command::ComputeRootConstants { index: 2, values });
        bound.apply(Command::ComputeRootSignature(1));
        assert_eq!(bound.compute_constants.len(), 1, "the same signature keeps");
        bound.apply(Command::ComputeRootSignature(2));
        assert!(bound.compute_constants.is_empty(), "a new signature drops");
        assert!(bound.graphics_constants.is_empty(), "not the graphics ones");
    }

    #[test]
    fn an_undescribed_pipeline_unbinds_the_one_before_it() {
        let (_, mut bound) = drawable();
        assert_eq!(draw_refusal(&bound, 0), None);
        bound.apply(Command::NoPipeline);
        assert_eq!(bound.pipeline, None);
        assert_eq!(draw_refusal(&bound, 0), Some(Refusal::NoPipeline));
        bound.apply(Command::Pipeline(PIPELINE));
        assert_eq!(draw_refusal(&bound, 0), None, "a later bind draws");
        bound.apply(Command::MeshPipeline(MeshGap::NoPixelShader));
        assert!(
            bound.mesh && bound.pipeline.is_none(),
            "a mesh bind unbinds"
        );
        assert_eq!(draw_refusal(&bound, 0), Some(Refusal::NoPipeline));
        bound.apply(Command::Pipeline(PIPELINE));
        assert!(!bound.mesh, "a later bind clears it");
        let mesh = Pipeline {
            mesh: true,
            ..PIPELINE
        };
        bound.apply(Command::Pipeline(mesh));
        assert!(
            bound.mesh && bound.pipeline == Some(mesh),
            "a described mesh pipeline binds as itself"
        );
    }

    #[test]
    fn a_mesh_gap_holds_until_the_next_pipeline_bind() {
        let unbinds = [
            Command::Pipeline(PIPELINE),
            Command::Pipeline(Pipeline {
                mesh: true,
                ..PIPELINE
            }),
            Command::NoPipeline,
            compute(7),
        ];
        for gap in [MeshGap::NoPixelShader, MeshGap::EntriesRefused] {
            for unbind in unbinds {
                let mut bound = Bound::default();
                bound.apply(Command::MeshPipeline(gap));
                assert_eq!(bound.mesh_gap, Some(gap));
                bound.apply(Command::Topology(Topology::TriangleList));
                assert_eq!(bound.mesh_gap, Some(gap), "other state keeps it");
                bound.apply(unbind);
                assert_eq!(bound.mesh_gap, None, "{unbind:?} clears it");
            }
        }
    }

    #[test]
    fn a_full_draw_sequence_is_not_refused() {
        let (r, bound) = drawable();
        assert_eq!(draw_refusal(&bound, 0), None);
        assert_eq!(bound.graphics_tables[&0], 0x40);
        assert_eq!(bound.render_targets.depth, Some(DEPTH));
        let handles = r.bytes(bound.render_targets.handles.unwrap()).unwrap();
        assert_eq!(handles, TARGET.to_le_bytes());
        assert_eq!(
            r.bytes(bound.blend_factor.unwrap()),
            Some(&f32_bytes(&[1.0; 4])[..])
        );
    }

    #[test]
    fn each_refusal_is_named() {
        let (_, bound) = drawable();
        let without_pipeline = Bound {
            pipeline: None,
            ..bound.clone()
        };
        assert_eq!(
            draw_refusal(&without_pipeline, 0),
            Some(Refusal::NoPipeline)
        );

        let without_signature = Bound {
            graphics_root_signature: None,
            ..bound.clone()
        };
        assert_eq!(
            draw_refusal(&without_signature, 0),
            Some(Refusal::NoRootSignature)
        );

        let not_carried = Bound {
            pipeline: Some(Pipeline {
                state_carried: false,
                ..PIPELINE
            }),
            ..bound.clone()
        };
        assert_eq!(
            draw_refusal(&not_carried, 0),
            Some(Refusal::StateNotCarried)
        );

        let mut untargeted = bound.clone();
        untargeted.apply(Command::RenderTargets(RenderTargets::default()));
        assert_eq!(draw_refusal(&untargeted, 0), Some(Refusal::NoTargets));
        let depth_only = Bound {
            render_targets: RenderTargets {
                depth: Some(DEPTH),
                ..RenderTargets::default()
            },
            ..bound.clone()
        };
        assert_eq!(
            draw_refusal(&depth_only, 0),
            None,
            "a depth-only pass draws"
        );
        let unnamed = Pipeline {
            depth_unnamed: true,
            ..PIPELINE
        };
        let depth_unnamed = Bound {
            pipeline: Some(unnamed),
            ..depth_only
        };
        assert_eq!(
            draw_refusal(&depth_unnamed, 0),
            Some(Refusal::DepthTargetUnnamed)
        );
        let mut colour_unnamed = Bound {
            pipeline: Some(unnamed),
            ..bound.clone()
        };
        colour_unnamed.render_targets.depth = None;
        assert_eq!(
            draw_refusal(&colour_unnamed, 0),
            None,
            "with no depth target there is nothing to test"
        );

        assert_eq!(draw_refusal(&bound, 1), Some(Refusal::StartInstance(1)));
    }
}
