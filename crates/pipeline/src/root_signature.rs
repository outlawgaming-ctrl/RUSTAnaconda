//! The title's root signatures, headless (design.md §5 step 4; the replay's
//! §9.9 step 11 needs each draw's root parameter kinds).
//!
//! `CreateRootSignature` is handed a serialised root signature: a DXBC
//! container with an `RTS0` part, or the bare part. [`parse`] reads either
//! into a [`RootLayout`]: each root parameter's kind, register, space and
//! visibility, and each static sampler's register. Anything else is a
//! [`RootSignatureError`] that names what was wrong, never a partial layout.
//!
//! The `RTS0` layout read here is the one the public sources give:
//! DirectXShaderCompiler's `include/dxc/DxilRootSignature/DxilRootSignature.h`
//! (`DxilContainerRootSignatureDesc`, `DxilContainerRootParameter`,
//! `DxilContainerRootDescriptorTable`, `DxilContainerDescriptorRange[1]`,
//! `DxilContainerRootDescriptor1`) and its serialiser
//! `lib/DxilRootSignature/DxilRootSignatureSerializer.cpp` (offsets count
//! from the part's first byte), with version 1.2's static sampler flags
//! from LLVM's `llvm/include/llvm/BinaryFormat/DXContainer.h`
//! (`dxbc::RTS0::v3::StaticSampler`). No code was taken from either.
//!
//! The title's blobs come from the host's `D3D12SerializeVersionedRootSignature`
//! after crates/api/src/root_signature.rs cleared the directly-indexed flags
//! `0x400` and `0x800`, which the host refuses: so a layout read here never
//! shows those two bits, whether the title asked for them or not.

use crate::dxbc::{self, PartError, DXBC_TAG};
use std::fmt;

/// The root signature part's tag.
const RTS0_TAG: [u8; 4] = *b"RTS0";

/// The bytes of one little-endian field.
const DWORD: usize = 4;
/// The bytes of a parameter's type, visibility and payload offset.
const PARAMETER: usize = 3 * DWORD;
/// Where a 1.1 or 1.2 root view keeps its flags, after register and space.
const VIEW_FLAGS_AT: usize = 2 * DWORD;
/// Where a descriptor range keeps, after type, count, register and space,
/// its flags then offset (1.1 and 1.2) or its offset (1.0).
const RANGE_FLAGS_AT: usize = 4 * DWORD;
/// Where a static sampler keeps its register, space and visibility, after
/// filter, three address modes, LOD bias, anisotropy, comparison, border
/// colour and the two LOD bounds.
const SAMPLER_REGISTER_AT: usize = 10 * DWORD;

// D3D_ROOT_SIGNATURE_VERSION: the serialised form's first field.
const VERSION_1_0: u32 = 1;
const VERSION_1_1: u32 = 2;
const VERSION_1_2: u32 = 3;

// D3D12_ROOT_PARAMETER_TYPE: what a root parameter holds.
const PARAMETER_TABLE: u32 = 0;
const PARAMETER_CONSTANTS: u32 = 1;
const PARAMETER_CBV: u32 = 2;
const PARAMETER_SRV: u32 = 3;
const PARAMETER_UAV: u32 = 4;

/// The most root parameters: a root signature holds 64 dwords and every
/// parameter costs at least one.
pub const MAX_PARAMETERS: u32 = 64;

/// A range's count that runs to the end of the heap.
const UNBOUNDED: u32 = u32::MAX;
/// A range offset that follows the previous range.
const APPEND: u32 = u32::MAX;

/// The names of `D3D12_SHADER_VISIBILITY`, by value.
const VISIBILITIES: [&str; 8] = [
    "all",
    "vertex",
    "hull",
    "domain",
    "geometry",
    "pixel",
    "amplification",
    "mesh",
];

/// The serialised form's version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    /// 1.0: no range or root view flags.
    V1_0,
    /// 1.1: range and root view flags.
    V1_1,
    /// 1.2: as 1.1, and static sampler flags.
    V1_2,
}

impl Version {
    /// The version the part's first field names.
    fn of(value: u32) -> Option<Version> {
        match value {
            VERSION_1_0 => Some(Version::V1_0),
            VERSION_1_1 => Some(Version::V1_1),
            VERSION_1_2 => Some(Version::V1_2),
            _ => None,
        }
    }

    /// The bytes of one descriptor range.
    fn range_bytes(self) -> usize {
        match self {
            Version::V1_0 => 5 * DWORD,
            Version::V1_1 | Version::V1_2 => 6 * DWORD,
        }
    }

    /// The bytes of one root view: register and space, then flags from 1.1.
    fn view_bytes(self) -> usize {
        match self {
            Version::V1_0 => 2 * DWORD,
            Version::V1_1 | Version::V1_2 => 3 * DWORD,
        }
    }

    /// The bytes of one static sampler: thirteen fields, then flags in 1.2.
    fn sampler_bytes(self) -> usize {
        match self {
            Version::V1_0 | Version::V1_1 => 13 * DWORD,
            Version::V1_2 => 14 * DWORD,
        }
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Version::V1_0 => "1.0",
            Version::V1_1 => "1.1",
            Version::V1_2 => "1.2",
        })
    }
}

/// What a descriptor range or a root view names, in the order of
/// `D3D12_DESCRIPTOR_RANGE_TYPE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Descriptor {
    /// A shader resource view, register `t`.
    Srv,
    /// An unordered access view, register `u`.
    Uav,
    /// A constant buffer view, register `b`.
    Cbv,
    /// A sampler, register `s`; never a root view.
    Sampler,
}

impl Descriptor {
    /// The range type `value` names.
    fn of_range(value: u32) -> Option<Descriptor> {
        [
            Descriptor::Srv,
            Descriptor::Uav,
            Descriptor::Cbv,
            Descriptor::Sampler,
        ]
        .get(usize::try_from(value).ok()?)
        .copied()
    }

    /// The register letter in HLSL.
    fn letter(self) -> char {
        match self {
            Descriptor::Srv => 't',
            Descriptor::Uav => 'u',
            Descriptor::Cbv => 'b',
            Descriptor::Sampler => 's',
        }
    }

    /// The kind as the layout line prints it: `CBV`, `SRV`, `UAV` or
    /// `sampler`.
    pub fn name(self) -> &'static str {
        match self {
            Descriptor::Srv => "SRV",
            Descriptor::Uav => "UAV",
            Descriptor::Cbv => "CBV",
            Descriptor::Sampler => "sampler",
        }
    }
}

/// A shader register and its space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Register {
    /// The register number (the first, for a range).
    pub index: u32,
    /// The register space.
    pub space: u32,
}

/// One range of a descriptor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    /// What the range's descriptors are.
    pub kind: Descriptor,
    /// How many, or `u32::MAX` for the rest of the heap.
    pub count: u32,
    /// The first register.
    pub register: Register,
    /// `D3D12_DESCRIPTOR_RANGE_FLAGS`; 0 in version 1.0.
    pub flags: u32,
    /// Descriptors from the table's start, or `u32::MAX` to follow the
    /// previous range.
    pub offset: u32,
}

/// What a root parameter holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParameterKind {
    /// A descriptor table: a heap address and its ranges.
    Table(Vec<Range>),
    /// 32-bit constants in the root.
    Constants {
        /// The constant buffer register they appear as.
        register: Register,
        /// How many dwords.
        count: u32,
    },
    /// A root view: a GPU address of a CBV, SRV or UAV, never a sampler.
    View {
        /// What the address is viewed as.
        kind: Descriptor,
        /// The register it appears as.
        register: Register,
        /// `D3D12_ROOT_DESCRIPTOR_FLAGS`; 0 in version 1.0.
        flags: u32,
    },
}

/// One root parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parameter {
    /// What it holds.
    pub kind: ParameterKind,
    /// `D3D12_SHADER_VISIBILITY`, one of the eight known values.
    pub visibility: u32,
}

/// One static sampler: where it is bound. Its filter, addressing and
/// level-of-detail fields are stepped over.
// shortcut: the sampler state itself is not kept; read it when host
// pipelines are built from these layouts (design.md §5 step 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticSampler {
    /// The sampler register.
    pub register: Register,
    /// `D3D12_SHADER_VISIBILITY`, one of the eight known values.
    pub visibility: u32,
}

/// A root signature, as read by [`parse`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootLayout {
    /// The serialised form's version.
    pub version: Version,
    /// `D3D12_ROOT_SIGNATURE_FLAGS`.
    pub flags: u32,
    /// The root parameters, in root order.
    pub parameters: Vec<Parameter>,
    /// The static samplers.
    pub static_samplers: Vec<StaticSampler>,
}

/// Why a blob is not read as a root signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RootSignatureError {
    /// `what`, at byte `at` of the blob or the part, runs past its end (or
    /// its offset does not fit in an address).
    Truncated {
        /// The field or array.
        what: &'static str,
        /// Where it starts.
        at: usize,
    },
    /// A DXBC container with no `RTS0` part.
    NoRootSignaturePart,
    /// A version other than 1.0, 1.1 and 1.2 (a blob that is neither a
    /// container nor a root signature part is refused here too).
    Version(u32),
    /// More than [`MAX_PARAMETERS`] root parameters.
    TooManyParameters(u32),
    /// A root parameter type other than table, constants, CBV, SRV and UAV.
    ParameterType {
        /// The parameter.
        parameter: usize,
        /// The type it gives.
        found: u32,
    },
    /// A descriptor range type other than SRV, UAV, CBV and sampler.
    RangeType {
        /// The table's parameter.
        parameter: usize,
        /// The range.
        range: usize,
        /// The type it gives.
        found: u32,
    },
    /// A shader visibility past mesh.
    Visibility {
        /// "parameter" or "static sampler".
        of: &'static str,
        /// Which.
        index: usize,
        /// The visibility it gives.
        found: u32,
    },
}

impl fmt::Display for RootSignatureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RootSignatureError::Truncated { what, at } => {
                write!(f, "{what} at byte {at} runs past the end")
            }
            RootSignatureError::NoRootSignaturePart => {
                f.write_str("a DXBC container without an RTS0 part")
            }
            RootSignatureError::Version(v) => write!(f, "root signature version {v:#x}"),
            RootSignatureError::TooManyParameters(n) => {
                write!(f, "{n} root parameters, past {MAX_PARAMETERS}")
            }
            RootSignatureError::ParameterType { parameter, found } => {
                write!(f, "parameter {parameter} has type {found}")
            }
            RootSignatureError::RangeType {
                parameter,
                range,
                found,
            } => write!(f, "parameter {parameter} range {range} has type {found}"),
            RootSignatureError::Visibility { of, index, found } => {
                write!(f, "{of} {index} has visibility {found}")
            }
        }
    }
}

impl std::error::Error for RootSignatureError {}

/// Reads a serialised root signature: a DXBC container holding an `RTS0`
/// part, or the bare part.
pub fn parse(blob: &[u8]) -> Result<RootLayout, RootSignatureError> {
    if blob.starts_with(&DXBC_TAG) {
        part(blob).and_then(parse_part)
    } else {
        parse_part(blob)
    }
}

/// The data of a DXBC container's first `RTS0` part.
fn part(container: &[u8]) -> Result<&[u8], RootSignatureError> {
    dxbc::part(container, RTS0_TAG, "RTS0 part").map_err(|e| match e {
        PartError::Truncated { what, at, .. } => truncated(what, at),
        PartError::Missing => RootSignatureError::NoRootSignaturePart,
    })
}

/// Reads the `RTS0` part's data; every offset in it counts from its first
/// byte.
fn parse_part(part: &[u8]) -> Result<RootLayout, RootSignatureError> {
    let [version, count, parameters_at, samplers, samplers_at, flags] =
        words(part, 0, "root signature header")?;
    let version = Version::of(version).ok_or(RootSignatureError::Version(version))?;
    if count > MAX_PARAMETERS {
        return Err(RootSignatureError::TooManyParameters(count));
    }
    let parameters = (0..as_index(count))
        .map(|index| {
            let at = element(as_index(parameters_at), index, PARAMETER, "parameter")?;
            parameter(part, version, index, at)
        })
        .collect::<Result<_, _>>()?;
    let static_samplers = (0..as_index(samplers))
        .map(|index| {
            let at = element(
                as_index(samplers_at),
                index,
                version.sampler_bytes(),
                "static sampler",
            )?;
            static_sampler(part, version, index, at)
        })
        .collect::<Result<_, _>>()?;
    Ok(RootLayout {
        version,
        flags,
        parameters,
        static_samplers,
    })
}

/// Root parameter `index`, whose header is at `at`.
fn parameter(
    part: &[u8],
    version: Version,
    index: usize,
    at: usize,
) -> Result<Parameter, RootSignatureError> {
    let [kind, visibility, payload] = words(part, at, "parameter")?;
    let visibility = checked_visibility("parameter", index, visibility)?;
    let payload = as_index(payload);
    let view = |kind| -> Result<ParameterKind, RootSignatureError> {
        let fields = bytes(part, payload, version.view_bytes(), "root view")?;
        let [register, space] = words(fields, 0, "root view")?;
        let flags = match version {
            Version::V1_0 => 0,
            Version::V1_1 | Version::V1_2 => words::<1>(fields, VIEW_FLAGS_AT, "root view")?[0],
        };
        Ok(ParameterKind::View {
            kind,
            register: Register {
                index: register,
                space,
            },
            flags,
        })
    };
    let kind = match kind {
        PARAMETER_TABLE => table(part, version, index, payload)?,
        PARAMETER_CONSTANTS => {
            let [register, space, count] = words(part, payload, "root constants")?;
            ParameterKind::Constants {
                register: Register {
                    index: register,
                    space,
                },
                count,
            }
        }
        PARAMETER_CBV => view(Descriptor::Cbv)?,
        PARAMETER_SRV => view(Descriptor::Srv)?,
        PARAMETER_UAV => view(Descriptor::Uav)?,
        found => {
            return Err(RootSignatureError::ParameterType {
                parameter: index,
                found,
            })
        }
    };
    Ok(Parameter { kind, visibility })
}

/// The descriptor table of parameter `parameter`, at `at`.
fn table(
    part: &[u8],
    version: Version,
    parameter: usize,
    at: usize,
) -> Result<ParameterKind, RootSignatureError> {
    let [count, ranges_at] = words(part, at, "descriptor table")?;
    (0..as_index(count))
        .map(|index| {
            let at = element(
                as_index(ranges_at),
                index,
                version.range_bytes(),
                "descriptor range",
            )?;
            let fields = bytes(part, at, version.range_bytes(), "descriptor range")?;
            let [kind, count, register, space] = words(fields, 0, "descriptor range")?;
            let (flags, offset) = match version {
                Version::V1_0 => (
                    0,
                    words::<1>(fields, RANGE_FLAGS_AT, "descriptor range")?[0],
                ),
                Version::V1_1 | Version::V1_2 => {
                    let [flags, offset] = words(fields, RANGE_FLAGS_AT, "descriptor range")?;
                    (flags, offset)
                }
            };
            Ok(Range {
                kind: Descriptor::of_range(kind).ok_or(RootSignatureError::RangeType {
                    parameter,
                    range: index,
                    found: kind,
                })?,
                count,
                register: Register {
                    index: register,
                    space,
                },
                flags,
                offset,
            })
        })
        .collect::<Result<_, _>>()
        .map(ParameterKind::Table)
}

/// Static sampler `index`, at `at`: its register, space and visibility are
/// its last three fields before 1.2's flags.
fn static_sampler(
    part: &[u8],
    version: Version,
    index: usize,
    at: usize,
) -> Result<StaticSampler, RootSignatureError> {
    let fields = bytes(part, at, version.sampler_bytes(), "static sampler")?;
    let [register, space, visibility] = words(fields, SAMPLER_REGISTER_AT, "static sampler")?;
    Ok(StaticSampler {
        register: Register {
            index: register,
            space,
        },
        visibility: checked_visibility("static sampler", index, visibility)?,
    })
}

/// `visibility`, when it is one of the known values.
fn checked_visibility(
    of: &'static str,
    index: usize,
    visibility: u32,
) -> Result<u32, RootSignatureError> {
    if as_index(visibility) < VISIBILITIES.len() {
        Ok(visibility)
    } else {
        Err(RootSignatureError::Visibility {
            of,
            index,
            found: visibility,
        })
    }
}

fn truncated(what: &'static str, at: usize) -> RootSignatureError {
    RootSignatureError::Truncated { what, at }
}

/// A 32-bit field as an index; on a target where it does not fit, a value
/// past any blob, which the bounds checks refuse.
fn as_index(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// Where element `index` of an array at `start` with `size`-byte elements
/// begins.
fn element(
    start: usize,
    index: usize,
    size: usize,
    what: &'static str,
) -> Result<usize, RootSignatureError> {
    index
        .checked_mul(size)
        .and_then(|offset| start.checked_add(offset))
        .ok_or(truncated(what, start))
}

/// The `len` bytes of `blob` at `at`.
fn bytes<'a>(
    blob: &'a [u8],
    at: usize,
    len: usize,
    what: &'static str,
) -> Result<&'a [u8], RootSignatureError> {
    at.checked_add(len)
        .and_then(|end| blob.get(at..end))
        .ok_or(truncated(what, at))
}

/// `N` little-endian dwords of `blob` at `at`.
fn words<const N: usize>(
    blob: &[u8],
    at: usize,
    what: &'static str,
) -> Result<[u32; N], RootSignatureError> {
    let fields = bytes(blob, at, N * DWORD, what)?;
    Ok(std::array::from_fn(|i| {
        let field = &fields[i * DWORD..(i + 1) * DWORD];
        u32::from_le_bytes(field.try_into().expect("a dword"))
    }))
}

impl fmt::Display for Register {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} space {}", self.index, self.space)
    }
}

/// `value`, or `word` when it is the `sentinel` that stands for it.
fn counted(value: u32, sentinel: u32, word: &'static str) -> String {
    if value == sentinel {
        word.into()
    } else {
        value.to_string()
    }
}

/// The name of a checked visibility.
fn visibility_name(visibility: u32) -> &'static str {
    VISIBILITIES
        .get(as_index(visibility))
        .copied()
        .unwrap_or("unknown")
}

impl fmt::Display for Range {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {} {}{} offset {}",
            self.kind.name(),
            counted(self.count, UNBOUNDED, "unbounded"),
            self.kind.letter(),
            self.register,
            counted(self.offset, APPEND, "append"),
        )?;
        if self.flags != 0 {
            write!(f, " flags {:#x}", self.flags)?;
        }
        Ok(())
    }
}

impl fmt::Display for Parameter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ParameterKind::Table(ranges) => {
                f.write_str("table [")?;
                for (i, range) in ranges.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{range}")?;
                }
                f.write_str("]")?;
            }
            ParameterKind::Constants { register, count } => {
                write!(f, "{count} constants b{register}")?;
            }
            ParameterKind::View {
                kind,
                register,
                flags,
            } => {
                write!(f, "root {} {}{register}", kind.name(), kind.letter())?;
                if *flags != 0 {
                    write!(f, " flags {flags:#x}")?;
                }
            }
        }
        write!(f, " {}", visibility_name(self.visibility))
    }
}

impl fmt::Display for RootLayout {
    /// One line, for the log.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "root signature {} flags {:#x}, {} parameters:",
            self.version,
            self.flags,
            self.parameters.len()
        )?;
        for (i, parameter) in self.parameters.iter().enumerate() {
            write!(f, " {i}: {parameter};")?;
        }
        write!(f, " {} static samplers:", self.static_samplers.len())?;
        for sampler in &self.static_samplers {
            write!(
                f,
                " s{} {};",
                sampler.register,
                visibility_name(sampler.visibility)
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
