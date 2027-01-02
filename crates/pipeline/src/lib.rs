//! `anaconda-pipeline`: the console's pipeline state streams, headless (§3,
//! §5 step 4).
//!
//! The title describes a pipeline as a stream of subobjects: each record is
//! a type tag and that type's structure, aligned like a pointer. [`parse`]
//! walks a stream record by record. A record's length comes from its type,
//! so a type whose size is not established cannot be stepped over: it is
//! [`PipelineError::Unknown`], never "ignore the rest", and no pipeline is
//! handed back.
//!
//! Types 0 to 22 have the layout of the public D3D12 structures. The types
//! above them are the console's own and are listed in [`CONSOLE_RECORDS`]
//! once their sizes are established, or decoded where their layout is read
//! out of real streams (type 0x18, a shader record).
//!
//! Pointers in a record are title addresses. They are handed over as numbers:
//! reading the shader code, input elements and other arrays they name is the
//! caller's work, with its own bounds checks.

use std::fmt;

mod carried;
pub mod dxbc;
pub mod launch;
pub mod root_signature;
pub use carried::{
    carried, depth_unnamed, dual_source, host_topology, may_reject, overwrites_all,
    rectangle_cull_ignored, Carried, OPAQUE, TOPOLOGY_LINE, TOPOLOGY_RECTANGLE, TOPOLOGY_TRIANGLE,
};

/// The alignment of every record and of a payload that holds a pointer.
const POINTER_ALIGN: usize = 8;
/// The bytes of a record's type tag.
const TAG_SIZE: usize = 4;

/// The render targets one pipeline can draw to.
pub const MAX_RENDER_TARGETS: usize = 8;

const ROOT_SIGNATURE: u32 = 0;
const VERTEX_SHADER: u32 = 1;
const PIXEL_SHADER: u32 = 2;
const DOMAIN_SHADER: u32 = 3;
const HULL_SHADER: u32 = 4;
const GEOMETRY_SHADER: u32 = 5;
const COMPUTE_SHADER: u32 = 6;
const STREAM_OUTPUT: u32 = 7;
const BLEND: u32 = 8;
const SAMPLE_MASK: u32 = 9;
const RASTERIZER: u32 = 10;
const DEPTH_STENCIL: u32 = 11;
const INPUT_LAYOUT: u32 = 12;
const STRIP_CUT_VALUE: u32 = 13;
const PRIMITIVE_TOPOLOGY: u32 = 14;
const RENDER_TARGET_FORMATS: u32 = 15;
const DEPTH_STENCIL_FORMAT: u32 = 16;
const SAMPLE_DESC: u32 = 17;
const NODE_MASK: u32 = 18;
const CACHED_PIPELINE: u32 = 19;
const FLAGS: u32 = 20;
/// The depth-stencil state with the depth bounds test.
const DEPTH_STENCIL_1: u32 = 21;
const VIEW_INSTANCING: u32 = 22;
/// The console's shader record that holds code in the vertex shader's
/// place: a tag, four zero bytes, then the code's address and length, the
/// layout of a shader record (2,930 of the 58,011 streams of run 53c, which
/// have it at byte 16 where the others have the vertex shader).
const PRIMITIVE_SHADER: u32 = 0x18;

/// A console-only subobject type and the bytes of its record, tag and
/// padding included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsoleRecord {
    /// The type tag.
    pub id: u32,
    /// The record's size in bytes, a multiple of the pointer size.
    pub size: usize,
}

/// The console-only subobject types whose sizes are established.
///
/// Pending: none is established yet, so every type above 22 is refused.
/// The public D3D12 headers do not define the console's types, and whether
/// the console numbers the types above 22 as the PC header does is not
/// established either, so nothing above 22 is taken from that header. Add a
/// row only from a size read out of real streams or the console's own
/// parser, and credit that source in CREDITS.md.
pub const CONSOLE_RECORDS: &[ConsoleRecord] = &[];

/// A shader stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Pixel,
    Domain,
    Hull,
    Geometry,
    Compute,
    /// The code of a [`PRIMITIVE_SHADER`] record, in the vertex shader's
    /// place. Which hardware stage it runs at is read from its container's
    /// stage slot; the name is a guess (a vertex shader run as the GPU's
    /// primitive shader) until a run shows it.
    Primitive,
}

/// Bytes in title memory: shader code or a cached pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blob {
    /// The title address of the first byte.
    pub address: u64,
    /// The length in bytes.
    pub len: u64,
}

/// What a stencil test does and when it passes. The fields are D3D12 enum
/// values, unchecked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StencilOps {
    pub fail: u32,
    pub depth_fail: u32,
    pub pass: u32,
    pub function: u32,
}

/// One render target's blend state. The factors and operations are D3D12
/// enum values, unchecked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TargetBlend {
    pub blend: bool,
    pub logic_op_enable: bool,
    pub source: u32,
    pub destination: u32,
    pub operation: u32,
    pub source_alpha: u32,
    pub destination_alpha: u32,
    pub operation_alpha: u32,
    pub logic_op: u32,
    pub write_mask: u8,
}

/// The blend state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Blend {
    pub alpha_to_coverage: bool,
    pub independent: bool,
    pub targets: [TargetBlend; MAX_RENDER_TARGETS],
}

/// The rasterizer state. The modes are D3D12 enum values, unchecked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rasterizer {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_counter_clockwise: bool,
    pub depth_bias: i32,
    /// An `f32`'s bits, kept as read so the state compares and hashes
    /// exactly (`f32::from_bits` gives the value).
    pub depth_bias_clamp: u32,
    /// An `f32`'s bits, as `depth_bias_clamp`.
    pub slope_scaled_depth_bias: u32,
    pub depth_clip: bool,
    pub multisample: bool,
    pub antialiased_line: bool,
    pub forced_sample_count: u32,
    pub conservative: u32,
}

/// The depth-stencil state. The mask and function are D3D12 enum values,
/// unchecked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DepthStencil {
    pub depth: bool,
    pub depth_write_mask: u32,
    pub depth_function: u32,
    pub stencil: bool,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front: StencilOps,
    pub back: StencilOps,
    /// Off for the older record (type 11), which has no such field.
    pub depth_bounds_test: bool,
}

/// The stream output state. The arrays are in title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamOutput {
    pub declarations: u64,
    pub declaration_count: u32,
    pub strides: u64,
    pub stride_count: u32,
    pub rasterized_stream: u32,
}

/// The bytes of one `D3D12_INPUT_ELEMENT_DESC` in the array an
/// [`Subobject::InputLayout`] names.
pub const INPUT_ELEMENT_BYTES: usize = 32;
/// The most elements one input layout has: D3D12's limit.
pub const MOST_INPUT_ELEMENTS: u32 = 32;
/// The most bytes of a semantic name read, its end included.
pub const MOST_SEMANTIC_BYTES: usize = 64;
/// `D3D12_APPEND_ALIGNED_ELEMENT`: the element follows the one before it.
/// Not an offset, and not worked out here (docs/shader-draw-form.md §9.9).
pub const APPEND_ALIGNED: u32 = 0xFFFF_FFFF;

/// Where each field of a `D3D12_INPUT_ELEMENT_DESC` is.
const ELEMENT_NAME_AT: usize = 0;
const ELEMENT_INDEX_AT: usize = 8;
const ELEMENT_FORMAT_AT: usize = 12;
const ELEMENT_SLOT_AT: usize = 16;
const ELEMENT_OFFSET_AT: usize = 20;
const ELEMENT_CLASS_AT: usize = 24;
const ELEMENT_STEP_AT: usize = 28;

/// One input element of a pipeline's input layout, as D3D12 numbers it.
/// `offset` is kept as the title gave it, [`APPEND_ALIGNED`] included.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct InputElement {
    pub semantic: String,
    pub index: u32,
    /// A DXGI format value.
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    /// Per vertex (0) or per instance (1).
    pub class: u32,
    /// Instances per element step; 0 for per-vertex data.
    pub step: u32,
}

/// Why an input layout is not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum InputLayoutError {
    /// More elements than [`MOST_INPUT_ELEMENTS`].
    Count(u32),
    /// A semantic name with no end within [`MOST_SEMANTIC_BYTES`].
    Unterminated,
}

impl fmt::Display for InputLayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InputLayoutError::Count(count) => {
                write!(f, "{count} input elements, over {MOST_INPUT_ELEMENTS}")
            }
            InputLayoutError::Unterminated => write!(
                f,
                "a semantic name with no end within {MOST_SEMANTIC_BYTES} bytes"
            ),
        }
    }
}

impl std::error::Error for InputLayoutError {}

/// The bytes of the element array of an input layout of `count` elements,
/// or why it is not read.
pub fn input_layout_bytes(count: u32) -> Result<usize, InputLayoutError> {
    if count > MOST_INPUT_ELEMENTS {
        return Err(InputLayoutError::Count(count));
    }
    Ok(count as usize * INPUT_ELEMENT_BYTES)
}

impl InputElement {
    /// The title address of the semantic name of the element `desc`.
    pub fn name_address(desc: &[u8; INPUT_ELEMENT_BYTES]) -> u64 {
        u64::from_le_bytes(field(desc, ELEMENT_NAME_AT))
    }

    /// The element `desc`, whose semantic name is at the start of `name`:
    /// the bytes read at [`InputElement::name_address`], at most
    /// [`MOST_SEMANTIC_BYTES`] of them counted.
    pub fn parse(
        desc: &[u8; INPUT_ELEMENT_BYTES],
        name: &[u8],
    ) -> Result<InputElement, InputLayoutError> {
        let capped = &name[..name.len().min(MOST_SEMANTIC_BYTES)];
        let end = capped
            .iter()
            .position(|&b| b == 0)
            .ok_or(InputLayoutError::Unterminated)?;
        let dword = |at| u32::from_le_bytes(field(desc, at));
        Ok(InputElement {
            semantic: String::from_utf8_lossy(&capped[..end]).into_owned(),
            index: dword(ELEMENT_INDEX_AT),
            format: dword(ELEMENT_FORMAT_AT),
            slot: dword(ELEMENT_SLOT_AT),
            offset: dword(ELEMENT_OFFSET_AT),
            class: dword(ELEMENT_CLASS_AT),
            step: dword(ELEMENT_STEP_AT),
        })
    }
}

/// The `N` bytes of `desc` at `at`; every caller's field is inside it.
fn field<const N: usize>(desc: &[u8; INPUT_ELEMENT_BYTES], at: usize) -> [u8; N] {
    desc[at..at + N]
        .try_into()
        .expect("a field inside the desc")
}

/// One decoded subobject.
#[derive(Clone, Debug, PartialEq)]
pub enum Subobject<'a> {
    /// The title's root signature object, by address.
    RootSignature(u64),
    /// A stage's code; `None` when the title leaves the stage empty.
    Shader {
        stage: Stage,
        code: Option<Blob>,
    },
    StreamOutput(StreamOutput),
    /// Boxed: eight targets make it several times the size of any other.
    Blend(Box<Blend>),
    SampleMask(u32),
    Rasterizer(Rasterizer),
    DepthStencil(DepthStencil),
    /// `count` input elements at the title address `elements`.
    InputLayout {
        elements: u64,
        count: u32,
    },
    /// The index value that cuts a strip, as a D3D12 enum value.
    StripCutValue(u32),
    /// The primitive topology type, as a D3D12 enum value.
    PrimitiveTopology(u32),
    /// The formats of the render targets in use, as DXGI format values.
    RenderTargetFormats {
        formats: [u32; MAX_RENDER_TARGETS],
        count: u32,
    },
    /// A DXGI format value.
    DepthStencilFormat(u32),
    SampleDesc {
        count: u32,
        quality: u32,
    },
    NodeMask(u32),
    /// A pipeline the title cached earlier; `None` when it passes none.
    CachedPipeline(Option<Blob>),
    Flags(u32),
    /// `count` view locations at the title address `locations`.
    ViewInstancing {
        count: u32,
        locations: u64,
        flags: u32,
    },
    /// A console-only record of a known size, not decoded: the translator
    /// refuses a pipeline whose console record it cannot map. `payload` is
    /// every byte after the tag.
    Console {
        id: u32,
        payload: &'a [u8],
    },
}

/// What a pipeline is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Graphics,
    Compute,
}

/// A parsed pipeline: every subobject of its stream, in stream order.
#[derive(Clone, Debug, PartialEq)]
pub struct Pipeline<'a> {
    pub kind: Kind,
    pub subobjects: Vec<Subobject<'a>>,
}

/// Why a stream is not a pipeline. `at` is the byte offset of the record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineError {
    /// The stream ends inside a record: the record is at least `needs`
    /// bytes, counted to the end of the field or padding that is missing.
    Truncated { at: usize, needs: usize },
    /// A type whose size is not established, so the walk cannot go on.
    Unknown { at: usize, id: u32 },
    /// A second record of a type, or of the other depth-stencil type.
    Duplicate { at: usize, id: u32 },
    /// A null address with a length, or an address with no length.
    Blob {
        at: usize,
        id: u32,
        address: u64,
        len: u64,
    },
    /// More render targets than a pipeline has.
    RenderTargets { at: usize, count: u32 },
    /// Compute code together with code of a graphics stage.
    Mixed,
    /// No stage has code.
    NoShader,
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            PipelineError::Truncated { at, needs } => write!(
                f,
                "the subobject at byte {at} is at least {needs} bytes and the stream ends first"
            ),
            PipelineError::Unknown { at, id } => write!(
                f,
                "subobject type {id} at byte {at}: its size is not established"
            ),
            PipelineError::Duplicate { at, id } => {
                write!(f, "a second subobject of type {id} at byte {at}")
            }
            PipelineError::Blob {
                at,
                id,
                address,
                len,
            } => write!(
                f,
                "subobject type {id} at byte {at}: address {address:#x} with length {len}"
            ),
            PipelineError::RenderTargets { at, count } => write!(
                f,
                "the subobject at byte {at} names {count} render targets, over {MAX_RENDER_TARGETS}"
            ),
            PipelineError::Mixed => write!(f, "compute code and graphics code in one pipeline"),
            PipelineError::NoShader => write!(f, "no stage has code"),
        }
    }
}

impl std::error::Error for PipelineError {}

/// Parses a pipeline state stream: all of it, or an error.
pub fn parse(stream: &[u8]) -> Result<Pipeline<'_>, PipelineError> {
    parse_with(stream, CONSOLE_RECORDS)
}

/// [`parse`] with the console table passed in, so the tests can show a
/// filled table at work.
fn parse_with<'a>(
    stream: &'a [u8],
    console: &[ConsoleRecord],
) -> Result<Pipeline<'a>, PipelineError> {
    let mut subobjects = Vec::new();
    let mut seen = Vec::new();
    let mut at = 0;
    while at < stream.len() {
        let mut record = Record::new(stream, at);
        let id = record.u32()?;
        let subobject = record.subobject(id, console)?;
        if seen.contains(&slot(id)) {
            return Err(PipelineError::Duplicate { at, id });
        }
        seen.push(slot(id));
        subobjects.push(subobject);
        at = record.end()?;
    }
    let kind = kind(&subobjects)?;
    Ok(Pipeline { kind, subobjects })
}

/// The state a type sets: both depth-stencil types set the same one.
fn slot(id: u32) -> u32 {
    if id == DEPTH_STENCIL_1 {
        DEPTH_STENCIL
    } else {
        id
    }
}

/// Graphics or compute, by the stages that have code.
fn kind(subobjects: &[Subobject<'_>]) -> Result<Kind, PipelineError> {
    let (mut graphics, mut compute) = (false, false);
    for subobject in subobjects {
        match subobject {
            Subobject::Shader {
                stage: Stage::Compute,
                code: Some(_),
            } => compute = true,
            Subobject::Shader { code: Some(_), .. } => graphics = true,
            _ => {}
        }
    }
    match (graphics, compute) {
        (true, false) => Ok(Kind::Graphics),
        (false, true) => Ok(Kind::Compute),
        (true, true) => Err(PipelineError::Mixed),
        (false, false) => Err(PipelineError::NoShader),
    }
}

/// One record being read. Fields are read in the order of the structure and
/// each read steps over the padding a C compiler puts before the field, so a
/// record's size falls out of its fields.
struct Record<'a> {
    stream: &'a [u8],
    /// The record's offset in the stream.
    start: usize,
    /// The next unread byte, from `start`.
    at: usize,
}

impl<'a> Record<'a> {
    fn new(stream: &'a [u8], start: usize) -> Record<'a> {
        Record {
            stream,
            start,
            at: 0,
        }
    }

    fn truncated(&self, needs: usize) -> PipelineError {
        PipelineError::Truncated {
            at: self.start,
            needs,
        }
    }

    /// Steps to the next multiple of `align`: the padding before a field or
    /// a structure of that alignment.
    fn align(&mut self, align: usize) {
        self.at = self.at.next_multiple_of(align);
    }

    /// The next field of `N` bytes, at its natural alignment.
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], PipelineError> {
        self.align(N);
        let end = self.at + N;
        let rest = self.stream[self.start..].get(self.at..);
        let field = rest.and_then(|rest| rest.first_chunk());
        self.at = end;
        field.copied().ok_or(self.truncated(end))
    }

    fn u8(&mut self) -> Result<u8, PipelineError> {
        Ok(u8::from_le_bytes(self.bytes()?))
    }

    fn u32(&mut self) -> Result<u32, PipelineError> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn i32(&mut self) -> Result<i32, PipelineError> {
        Ok(i32::from_le_bytes(self.bytes()?))
    }

    /// A pointer or a `SIZE_T`.
    fn u64(&mut self) -> Result<u64, PipelineError> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    /// A `BOOL`: any value but zero is true.
    fn bool(&mut self) -> Result<bool, PipelineError> {
        Ok(self.u32()? != 0)
    }

    /// The offset of the record after this one: the fields read, padded to
    /// the record alignment. The padding must be in the stream too.
    fn end(mut self) -> Result<usize, PipelineError> {
        self.align(POINTER_ALIGN);
        let end = self.start + self.at;
        if end > self.stream.len() {
            return Err(self.truncated(self.at));
        }
        Ok(end)
    }

    /// The payload of a record of type `id`, the tag already read.
    fn subobject(
        &mut self,
        id: u32,
        console: &[ConsoleRecord],
    ) -> Result<Subobject<'a>, PipelineError> {
        Ok(match id {
            ROOT_SIGNATURE => Subobject::RootSignature(self.u64()?),
            VERTEX_SHADER => self.shader(id, Stage::Vertex)?,
            PIXEL_SHADER => self.shader(id, Stage::Pixel)?,
            DOMAIN_SHADER => self.shader(id, Stage::Domain)?,
            HULL_SHADER => self.shader(id, Stage::Hull)?,
            GEOMETRY_SHADER => self.shader(id, Stage::Geometry)?,
            PRIMITIVE_SHADER => self.shader(id, Stage::Primitive)?,
            COMPUTE_SHADER => self.shader(id, Stage::Compute)?,
            STREAM_OUTPUT => Subobject::StreamOutput(StreamOutput {
                declarations: self.u64()?,
                declaration_count: self.u32()?,
                strides: self.u64()?,
                stride_count: self.u32()?,
                rasterized_stream: self.u32()?,
            }),
            BLEND => Subobject::Blend(Box::new(self.blend()?)),
            SAMPLE_MASK => Subobject::SampleMask(self.u32()?),
            RASTERIZER => Subobject::Rasterizer(self.rasterizer()?),
            DEPTH_STENCIL | DEPTH_STENCIL_1 => {
                Subobject::DepthStencil(self.depth_stencil(id == DEPTH_STENCIL_1)?)
            }
            INPUT_LAYOUT => Subobject::InputLayout {
                elements: self.u64()?,
                count: self.u32()?,
            },
            STRIP_CUT_VALUE => Subobject::StripCutValue(self.u32()?),
            PRIMITIVE_TOPOLOGY => Subobject::PrimitiveTopology(self.u32()?),
            RENDER_TARGET_FORMATS => self.render_target_formats()?,
            DEPTH_STENCIL_FORMAT => Subobject::DepthStencilFormat(self.u32()?),
            SAMPLE_DESC => Subobject::SampleDesc {
                count: self.u32()?,
                quality: self.u32()?,
            },
            NODE_MASK => Subobject::NodeMask(self.u32()?),
            CACHED_PIPELINE => Subobject::CachedPipeline(self.blob(id)?),
            FLAGS => Subobject::Flags(self.u32()?),
            VIEW_INSTANCING => {
                // The pointer after the count makes the whole payload
                // pointer-aligned, so the count is not right after the tag.
                self.align(POINTER_ALIGN);
                Subobject::ViewInstancing {
                    count: self.u32()?,
                    locations: self.u64()?,
                    flags: self.u32()?,
                }
            }
            _ => self.console(id, console)?,
        })
    }

    fn console(
        &mut self,
        id: u32,
        console: &[ConsoleRecord],
    ) -> Result<Subobject<'a>, PipelineError> {
        let unknown = PipelineError::Unknown { at: self.start, id };
        let size = console.iter().find(|r| r.id == id).ok_or(unknown)?.size;
        let record = self.stream[self.start..].get(..size);
        let payload = &record.ok_or(self.truncated(size))?[TAG_SIZE..];
        self.at = size;
        Ok(Subobject::Console { id, payload })
    }

    /// An address and a length: both zero is no blob, one zero is an error.
    fn blob(&mut self, id: u32) -> Result<Option<Blob>, PipelineError> {
        let (address, len) = (self.u64()?, self.u64()?);
        match (address, len) {
            (0, 0) => Ok(None),
            (0, _) | (_, 0) => Err(PipelineError::Blob {
                at: self.start,
                id,
                address,
                len,
            }),
            _ => Ok(Some(Blob { address, len })),
        }
    }

    fn shader(&mut self, id: u32, stage: Stage) -> Result<Subobject<'a>, PipelineError> {
        let code = self.blob(id)?;
        Ok(Subobject::Shader { stage, code })
    }

    fn target_blend(&mut self) -> Result<TargetBlend, PipelineError> {
        Ok(TargetBlend {
            blend: self.bool()?,
            logic_op_enable: self.bool()?,
            source: self.u32()?,
            destination: self.u32()?,
            operation: self.u32()?,
            source_alpha: self.u32()?,
            destination_alpha: self.u32()?,
            operation_alpha: self.u32()?,
            logic_op: self.u32()?,
            // A byte: the next field read steps over the padding after it.
            write_mask: self.u8()?,
        })
    }

    fn blend(&mut self) -> Result<Blend, PipelineError> {
        let alpha_to_coverage = self.bool()?;
        let independent = self.bool()?;
        let mut targets = [self.target_blend()?; MAX_RENDER_TARGETS];
        for target in &mut targets[1..] {
            *target = self.target_blend()?;
        }
        Ok(Blend {
            alpha_to_coverage,
            independent,
            targets,
        })
    }

    fn rasterizer(&mut self) -> Result<Rasterizer, PipelineError> {
        Ok(Rasterizer {
            fill_mode: self.u32()?,
            cull_mode: self.u32()?,
            front_counter_clockwise: self.bool()?,
            depth_bias: self.i32()?,
            depth_bias_clamp: self.u32()?,
            slope_scaled_depth_bias: self.u32()?,
            depth_clip: self.bool()?,
            multisample: self.bool()?,
            antialiased_line: self.bool()?,
            forced_sample_count: self.u32()?,
            conservative: self.u32()?,
        })
    }

    fn stencil_ops(&mut self) -> Result<StencilOps, PipelineError> {
        Ok(StencilOps {
            fail: self.u32()?,
            depth_fail: self.u32()?,
            pass: self.u32()?,
            function: self.u32()?,
        })
    }

    fn depth_stencil(&mut self, with_bounds_test: bool) -> Result<DepthStencil, PipelineError> {
        Ok(DepthStencil {
            depth: self.bool()?,
            depth_write_mask: self.u32()?,
            depth_function: self.u32()?,
            stencil: self.bool()?,
            stencil_read_mask: self.u8()?,
            stencil_write_mask: self.u8()?,
            front: self.stencil_ops()?,
            back: self.stencil_ops()?,
            depth_bounds_test: with_bounds_test && self.bool()?,
        })
    }

    fn render_target_formats(&mut self) -> Result<Subobject<'a>, PipelineError> {
        let mut formats = [0; MAX_RENDER_TARGETS];
        for format in &mut formats {
            *format = self.u32()?;
        }
        let count = self.u32()?;
        if count as usize > MAX_RENDER_TARGETS {
            return Err(PipelineError::RenderTargets {
                at: self.start,
                count,
            });
        }
        Ok(Subobject::RenderTargetFormats { formats, count })
    }
}

#[cfg(test)]
mod tests;
