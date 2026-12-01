//! UNWIND_INFO: the prolog's unwind codes, the frame register, an
//! exception or termination handler with its language data, or a chained
//! parent entry. Version 1 is read as Microsoft's public x64
//! exception-handling documentation describes it.
//!
//! Version 2 adds epilog descriptors (op 6) at the front of the code
//! array. Microsoft's public documentation does not describe them, so
//! their layout here (`add_epilog`) is unverified: no real file has been
//! compared against it (the one title checked so far has no version 2
//! entries), and llvm-readobj 18 crashes on any version 2 UNWIND_INFO, so
//! it cannot cross-check them either. Only this module's own tests check
//! the layout until a newer llvm-readobj (one that prints UOP_Epilog) is
//! available to compare against. The census counts version 2 functions so
//! a file that has them shows up.
//!
//! A parser and census only. On Windows the system unwinds title frames
//! from the registered table; this module checks that every entry can be
//! read and counts what the title relies on (handlers, chains, versions).

use crate::pdata::{self, field as entry_field, RuntimeFunction};
use crate::pe::{malformed as malformed_in, Executable};
use crate::LoadError;
use std::collections::{BTreeMap, HashMap};

const WHAT: &str = "unwind info";

/// Field offsets of the UNWIND_INFO header.
pub(crate) mod field {
    pub const VERSION_AND_FLAGS: usize = 0;
    pub const PROLOG_SIZE: usize = 1;
    pub const CODE_COUNT: usize = 2;
    pub const FRAME: usize = 3;
    /// The unwind code array follows the header.
    pub const CODES: u32 = 4;
}

/// Bytes of one unwind code slot.
pub(crate) const CODE_SIZE: u32 = 2;
/// Bytes of the handler RVA after the code array.
pub(crate) const HANDLER_SIZE: u32 = 4;
const VERSION_MASK: u8 = 0x07;
/// The flags sit above the version in the header's first byte.
pub(crate) const FLAGS_SHIFT: u8 = 3;
const NIBBLE_MASK: u8 = 0x0f;
const NIBBLE_SHIFT: u8 = 4;
/// The frame offset field counts 16-byte units.
const FRAME_OFFSET_UNIT: u16 = 16;
/// Versions this parser reads.
const VERSIONS: std::ops::RangeInclusive<u8> = 1..=2;
/// The first version with epilog codes.
const EPILOG_VERSION: u8 = 2;

/// Longest chain of chained unwind infos followed from one function.
/// Compilers chain once or twice; a loop in the file would never end.
pub const MAX_CHAIN_DEPTH: u32 = 32;

/// UNWIND_INFO flag bits.
pub mod flag {
    /// UNW_FLAG_EHANDLER: the handler runs while searching for a handler.
    pub const EXCEPTION_HANDLER: u8 = 0x1;
    /// UNW_FLAG_UHANDLER: the handler runs while unwinding.
    pub const TERMINATION_HANDLER: u8 = 0x2;
    /// UNW_FLAG_CHAININFO: a parent entry follows the codes in place of a
    /// handler.
    pub const CHAINED: u8 = 0x4;
    /// Every flag this format defines.
    pub(crate) const KNOWN: u8 = EXCEPTION_HANDLER | TERMINATION_HANDLER | CHAINED;
    /// Either handler flag.
    pub(crate) const ANY_HANDLER: u8 = EXCEPTION_HANDLER | TERMINATION_HANDLER;
}

/// Unwind operation codes (UWOP_*).
pub(crate) mod op {
    pub const PUSH_NONVOL: u8 = 0;
    pub const ALLOC_LARGE: u8 = 1;
    pub const ALLOC_SMALL: u8 = 2;
    pub const SET_FPREG: u8 = 3;
    pub const SAVE_NONVOL: u8 = 4;
    pub const SAVE_NONVOL_FAR: u8 = 5;
    /// Version 2 only: an epilog descriptor.
    pub const EPILOG: u8 = 6;
    pub const SAVE_XMM128: u8 = 8;
    pub const SAVE_XMM128_FAR: u8 = 9;
    pub const PUSH_MACHFRAME: u8 = 10;
}

/// ALLOC_LARGE's op info: the size in one slot, scaled by 8.
const ALLOC_LARGE_SCALED: u8 = 0;
/// ALLOC_LARGE's op info: the size in two slots, unscaled.
const ALLOC_LARGE_UNSCALED: u8 = 1;
/// Stack slots are 8 bytes; small allocations and SAVE_NONVOL offsets count them.
const STACK_SLOT: u32 = 8;
/// SAVE_XMM128 offsets count 16-byte units.
const XMM_SLOT: u32 = 16;
/// PUSH_MACHFRAME's op info is 0 (no error code) or 1 (error code pushed).
const MACHFRAME_WITH_ERROR_CODE: u8 = 1;
/// Bit 0 of the first epilog descriptor's op info: an epilog ends the
/// function, its start `epilog size` bytes before the end.
const EPILOG_AT_END: u8 = 1;

/// One prolog operation the unwinder undoes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnwindOp {
    /// A push of a non-volatile register (by x86-64 register number).
    PushNonvol {
        /// The register number (0 = rax ... 15 = r15).
        register: u8,
    },
    /// A stack allocation of 8 to 128 bytes.
    AllocSmall {
        /// Bytes allocated.
        size: u32,
    },
    /// A larger stack allocation.
    AllocLarge {
        /// Bytes allocated.
        size: u32,
    },
    /// The frame register is set to rsp plus the frame offset.
    SetFramePointer,
    /// A non-volatile register saved with a mov.
    SaveNonvol {
        /// The register number.
        register: u8,
        /// Offset of the save from the frame base.
        offset: u32,
    },
    /// An xmm register saved with a movaps.
    SaveXmm128 {
        /// The xmm register number.
        register: u8,
        /// Offset of the save from the frame base.
        offset: u32,
    },
    /// A machine frame pushed by a trap or interrupt.
    PushMachineFrame {
        /// Whether an error code was pushed as well.
        error_code: bool,
    },
}

/// One prolog unwind code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnwindCode {
    /// Offset in the prolog of the end of the instruction it describes.
    pub prolog_offset: u8,
    /// What the instruction did.
    pub op: UnwindOp,
}

/// The frame register, when the function has one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramePointer {
    /// The register number.
    pub register: u8,
    /// Bytes from rsp the register points at.
    pub offset: u16,
}

/// What follows the code array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    /// Nothing.
    None,
    /// An exception or termination handler.
    Handler {
        /// RVA of the handler, in an executable section.
        handler: u32,
        /// RVA of the handler's language-specific data, which follows the
        /// handler RVA; its layout and size are the handler's own.
        data: u32,
    },
    /// The parent entry whose unwind info continues this one.
    Chained(RuntimeFunction),
}

/// One parsed UNWIND_INFO.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnwindInfo {
    /// The format version: 1 or 2.
    pub version: u8,
    /// [`flag`] bits.
    pub flags: u8,
    /// Bytes of the prolog.
    pub prolog_size: u8,
    /// The frame register, if any.
    pub frame: Option<FramePointer>,
    /// The prolog codes, in table order (last instruction first).
    pub codes: Vec<UnwindCode>,
    /// Version 2: bytes of each epilog, if the function lists epilogs.
    pub epilog_size: Option<u8>,
    /// Version 2: where each epilog starts, as bytes before the function's
    /// end. Each is at least `epilog_size`; [`census`] also checks that it
    /// is inside the function, which `parse` alone cannot know.
    pub epilogs: Vec<u16>,
    /// The handler or the chained parent.
    pub tail: Tail,
}

/// The UNWIND_INFO at `rva`, with every slot read inside the image and
/// every code, handler and parent entry checked.
pub fn parse(exe: &Executable, rva: u32) -> Result<UnwindInfo, LoadError> {
    let header: [u8; field::CODES as usize] = exe.read_rva(rva, WHAT)?;
    let version = header[field::VERSION_AND_FLAGS] & VERSION_MASK;
    let flags = header[field::VERSION_AND_FLAGS] >> FLAGS_SHIFT;
    if !VERSIONS.contains(&version) {
        return Err(LoadError::Unsupported {
            what: WHAT,
            detail: format!("version {version} at {rva:#x}"),
        });
    }
    if flags & !flag::KNOWN != 0 {
        return Err(malformed(format!("unknown flags {flags:#x} at {rva:#x}")));
    }
    if flags & flag::CHAINED != 0 && flags & flag::ANY_HANDLER != 0 {
        return Err(malformed(format!(
            "flags {flags:#x} at {rva:#x} name both a handler and a parent"
        )));
    }
    let prolog_size = header[field::PROLOG_SIZE];
    let count = u32::from(header[field::CODE_COUNT]);
    let frame_register = header[field::FRAME] & NIBBLE_MASK;
    let frame = (frame_register != 0).then(|| FramePointer {
        register: frame_register,
        offset: u16::from(header[field::FRAME] >> NIBBLE_SHIFT) * FRAME_OFFSET_UNIT,
    });
    // The header was read, so rva is inside the image (under 2^30 bytes)
    // and at most 255 slots past it cannot overflow.
    let codes_at = rva + field::CODES;
    let slots = (0..count)
        .map(|i| {
            Ok(u16::from_le_bytes(
                exe.read_rva(codes_at + i * CODE_SIZE, WHAT)?,
            ))
        })
        .collect::<Result<Vec<_>, LoadError>>()?;
    let decoded = decode(version, prolog_size, frame.is_some(), &slots)
        .map_err(|e| e.in_context(format_args!("at {rva:#x}")))?;
    // The code array is padded to an even number of slots.
    let tail_at = codes_at + count.next_multiple_of(2) * CODE_SIZE;
    let tail =
        read_tail(exe, flags, tail_at).map_err(|e| e.in_context(format_args!("at {rva:#x}")))?;
    Ok(UnwindInfo {
        version,
        flags,
        prolog_size,
        frame,
        codes: decoded.codes,
        epilog_size: decoded.epilog_size,
        epilogs: decoded.epilogs,
        tail,
    })
}

/// Counts over every function's unwind info.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Census {
    /// Functions counted.
    pub functions: usize,
    /// Functions by the version of their own unwind info.
    pub versions: BTreeMap<u8, usize>,
    /// Functions whose own unwind info is chained to a parent.
    pub chained: usize,
    /// Functions whose own unwind info names a handler, by handler RVA.
    pub handlers: BTreeMap<u32, usize>,
    /// Of those, the ones flagged as exception handlers.
    pub exception_handlers: usize,
    /// Of those, the ones flagged as termination handlers.
    pub termination_handlers: usize,
    /// Chained functions whose primary unwind info names a handler, which
    /// covers them too.
    pub chained_to_handler: usize,
    /// Version 2 functions that list epilogs.
    pub with_epilogs: usize,
    /// Unwind infos parsed, chained parents included: each distinct one
    /// once, however many functions share it.
    pub unwind_infos: usize,
}

impl Census {
    /// Functions whose own unwind info names a handler.
    pub fn with_handler(&self) -> usize {
        self.handlers.values().sum()
    }
}

/// Parses every function's unwind info, following chains at most
/// `max_depth` links, checks that version 2 epilogs lie inside their
/// function, and counts versions, chains and handlers.
///
/// Each distinct unwind info is parsed and its chain resolved once, so
/// functions that share an info or a deep chain cost no more than
/// functions that do not.
pub fn census(
    exe: &Executable,
    functions: &[RuntimeFunction],
    max_depth: u32,
) -> Result<Census, LoadError> {
    let mut census = Census {
        functions: functions.len(),
        ..Census::default()
    };
    let mut resolver = Resolver::new(exe, max_depth);
    for f in functions {
        let own = resolver
            .resolve(f.unwind_info)
            .and_then(|own| check_epilogs(f, own.farthest_epilog).map(|()| own))
            .map_err(|e| e.in_context(format_args!("function {:#x}", f.begin)))?;
        *census.versions.entry(own.version).or_default() += 1;
        if own.farthest_epilog.is_some() {
            census.with_epilogs += 1;
        }
        match (own.handler, own.parent) {
            (Some(handler), _) => {
                *census.handlers.entry(handler).or_default() += 1;
                if own.flags & flag::EXCEPTION_HANDLER != 0 {
                    census.exception_handlers += 1;
                }
                if own.flags & flag::TERMINATION_HANDLER != 0 {
                    census.termination_handlers += 1;
                }
            }
            (None, Some(_)) => {
                census.chained += 1;
                if own.primary_handler {
                    census.chained_to_handler += 1;
                }
            }
            (None, None) => {}
        }
    }
    census.unwind_infos = resolver.parsed;
    Ok(census)
}

/// What the census keeps of one unwind info once its chain is resolved.
#[derive(Clone, Copy)]
struct Resolved {
    version: u8,
    flags: u8,
    /// Version 2: the largest epilog distance from the function's end.
    farthest_epilog: Option<u16>,
    /// The handler RVA, when this info names one.
    handler: Option<u32>,
    /// The parent entry, when this info is chained.
    parent: Option<RuntimeFunction>,
    /// Chain links from this info to its primary one.
    links: u32,
    /// Whether the primary info names a handler.
    primary_handler: bool,
}

impl Resolved {
    /// `info` on its own; [`Resolver::resolve`] fills in the chain fields.
    fn own(info: &UnwindInfo) -> Self {
        let (handler, parent) = match info.tail {
            Tail::None => (None, None),
            Tail::Handler { handler, .. } => (Some(handler), None),
            Tail::Chained(parent) => (None, Some(parent)),
        };
        Resolved {
            version: info.version,
            flags: info.flags,
            farthest_epilog: info.epilogs.iter().max().copied(),
            handler,
            parent,
            links: 0,
            primary_handler: handler.is_some(),
        }
    }
}

/// Resolves unwind infos for the census, each once.
struct Resolver<'e, 'a> {
    exe: &'e Executable<'a>,
    /// Most chain links followed from one info.
    max_depth: u32,
    /// Every info resolved so far, by RVA.
    resolved: HashMap<u32, Resolved>,
    /// Infos parsed so far.
    parsed: usize,
}

impl<'e, 'a> Resolver<'e, 'a> {
    fn new(exe: &'e Executable<'a>, max_depth: u32) -> Self {
        Resolver {
            exe,
            max_depth,
            resolved: HashMap::new(),
            parsed: 0,
        }
    }

    /// The info at `rva` with its chain resolved, from `resolved` when it
    /// is there. Otherwise parses each info up the chain until one already
    /// resolved or the primary one, refusing more than `max_depth` links
    /// (which also ends a loop), and records each.
    fn resolve(&mut self, rva: u32) -> Result<Resolved, LoadError> {
        let max_depth = self.max_depth;
        let too_long = || {
            malformed(format!(
                "chain from {rva:#x} is longer than {max_depth} links (a loop?)"
            ))
        };
        let mut pending: Vec<(u32, Resolved)> = Vec::new();
        let mut next = Some(rva);
        while let Some(at) = next.filter(|at| !self.resolved.contains_key(at)) {
            // Every pending info is chained, so this many links are taken.
            if pending.len() as u32 > max_depth {
                return Err(too_long());
            }
            let own = Resolved::own(&parse(self.exe, at)?);
            self.parsed += 1;
            next = own.parent.map(|p| p.unwind_info);
            pending.push((at, own));
        }
        // From the primary end back to `rva`, so each parent is resolved
        // first.
        for (at, mut own) in pending.into_iter().rev() {
            if let Some(parent) = own.parent {
                let up = self.resolved[&parent.unwind_info];
                check_epilogs(&parent, up.farthest_epilog)
                    .map_err(|e| e.in_context("chained parent"))?;
                own.links = up.links + 1;
                if own.links > max_depth {
                    return Err(too_long());
                }
                own.primary_handler = up.primary_handler;
            }
            self.resolved.insert(at, own);
        }
        Ok(self.resolved[&rva])
    }
}

/// Checks that version 2 epilogs lie inside `f`: the farthest one starts
/// no more than the function's length before its end.
fn check_epilogs(f: &RuntimeFunction, farthest: Option<u16>) -> Result<(), LoadError> {
    let length = f.end.saturating_sub(f.begin);
    match farthest {
        Some(distance) if u32::from(distance) > length => Err(malformed(format!(
            "epilog {distance:#x} bytes before the end of {:#x}..{:#x} starts before the function",
            f.begin, f.end
        ))),
        _ => Ok(()),
    }
}

/// The decoded code array.
struct Decoded {
    codes: Vec<UnwindCode>,
    epilog_size: Option<u8>,
    epilogs: Vec<u16>,
}

/// Decodes the code array's `slots`. A code's operation says how many
/// slots it takes; a code that runs past the array is an error.
fn decode(
    version: u8,
    prolog_size: u8,
    has_frame: bool,
    slots: &[u16],
) -> Result<Decoded, LoadError> {
    let mut out = Decoded {
        codes: Vec::with_capacity(slots.len()),
        epilog_size: None,
        epilogs: Vec::new(),
    };
    let mut i = 0;
    while i < slots.len() {
        let [prolog_offset, op_and_info] = slots[i].to_le_bytes();
        let operation = op_and_info & NIBBLE_MASK;
        let info = op_and_info >> NIBBLE_SHIFT;
        let bad = |detail: String| malformed(format!("code {i}: {detail}"));
        let extra = |n: usize| {
            slots.get(i + 1..i + 1 + n).ok_or_else(|| {
                bad(format!(
                    "op {operation} needs {n} more slot(s), only {} of {} remain",
                    slots.len() - i - 1,
                    slots.len()
                ))
            })
        };
        let wide = |s: &[u16]| u32::from(s[0]) | u32::from(s[1]) << 16;
        let (unwind_op, used) = match operation {
            op::PUSH_NONVOL => (UnwindOp::PushNonvol { register: info }, 0),
            op::ALLOC_SMALL => (
                UnwindOp::AllocSmall {
                    size: u32::from(info) * STACK_SLOT + STACK_SLOT,
                },
                0,
            ),
            op::ALLOC_LARGE if info == ALLOC_LARGE_SCALED => (
                UnwindOp::AllocLarge {
                    size: u32::from(extra(1)?[0]) * STACK_SLOT,
                },
                1,
            ),
            op::ALLOC_LARGE if info == ALLOC_LARGE_UNSCALED => (
                UnwindOp::AllocLarge {
                    size: wide(extra(2)?),
                },
                2,
            ),
            op::ALLOC_LARGE => return Err(bad(format!("large allocation with op info {info}"))),
            op::SET_FPREG if !has_frame => {
                return Err(bad("sets a frame register the header does not name".into()))
            }
            op::SET_FPREG => (UnwindOp::SetFramePointer, 0),
            op::SAVE_NONVOL => (
                UnwindOp::SaveNonvol {
                    register: info,
                    offset: u32::from(extra(1)?[0]) * STACK_SLOT,
                },
                1,
            ),
            op::SAVE_NONVOL_FAR => (
                UnwindOp::SaveNonvol {
                    register: info,
                    offset: wide(extra(2)?),
                },
                2,
            ),
            op::SAVE_XMM128 => (
                UnwindOp::SaveXmm128 {
                    register: info,
                    offset: u32::from(extra(1)?[0]) * XMM_SLOT,
                },
                1,
            ),
            op::SAVE_XMM128_FAR => (
                UnwindOp::SaveXmm128 {
                    register: info,
                    offset: wide(extra(2)?),
                },
                2,
            ),
            op::PUSH_MACHFRAME if info <= MACHFRAME_WITH_ERROR_CODE => (
                UnwindOp::PushMachineFrame {
                    error_code: info == MACHFRAME_WITH_ERROR_CODE,
                },
                0,
            ),
            op::PUSH_MACHFRAME => return Err(bad(format!("machine frame with op info {info}"))),
            op::EPILOG if version >= EPILOG_VERSION && !out.codes.is_empty() => {
                return Err(bad("epilog descriptor after the prolog codes".into()))
            }
            op::EPILOG if version >= EPILOG_VERSION => {
                add_epilog(&mut out, prolog_offset, info).map_err(bad)?;
                i += 1;
                continue;
            }
            other => {
                return Err(bad(format!(
                    "op {other} is not defined in version {version}"
                )))
            }
        };
        if prolog_offset > prolog_size {
            return Err(bad(format!(
                "prolog offset {prolog_offset} is past the {prolog_size}-byte prolog"
            )));
        }
        out.codes.push(UnwindCode {
            prolog_offset,
            op: unwind_op,
        });
        i += 1 + used;
    }
    Ok(out)
}

/// Records one version 2 epilog descriptor. The first gives the size every
/// epilog shares and, with [`EPILOG_AT_END`], an epilog ending the
/// function; each later one gives an epilog's start as a 12-bit distance
/// before the function's end (low 8 bits in the offset byte, high 4 in the
/// op info). A distance of 0 describes no epilog: it pads the list. A
/// distance shorter than the epilog size would run past the function's
/// end, and is refused.
///
/// This layout is not in Microsoft's public documentation and has not been
/// checked against a real file (see the module documentation).
fn add_epilog(out: &mut Decoded, offset_byte: u8, info: u8) -> Result<(), String> {
    let Some(size) = out.epilog_size else {
        out.epilog_size = Some(offset_byte);
        if info & EPILOG_AT_END != 0 {
            out.epilogs.push(u16::from(offset_byte));
        }
        return Ok(());
    };
    let distance = u16::from(offset_byte) | u16::from(info) << 8;
    if distance == 0 {
        return Ok(());
    }
    if distance < u16::from(size) {
        return Err(format!(
            "epilog {distance:#x} bytes before the end is shorter than the {size}-byte epilog"
        ));
    }
    out.epilogs.push(distance);
    Ok(())
}

/// The handler or parent entry at `at`, as `flags` says.
fn read_tail(exe: &Executable, flags: u8, at: u32) -> Result<Tail, LoadError> {
    if flags & flag::CHAINED != 0 {
        let parent =
            RuntimeFunction::from_bytes(&exe.read_rva::<{ entry_field::ENTRY_SIZE }>(at, WHAT)?);
        pdata::check_entry(exe, &parent, WHAT).map_err(|e| e.in_context("chained parent"))?;
        return Ok(Tail::Chained(parent));
    }
    if flags & flag::ANY_HANDLER == 0 {
        return Ok(Tail::None);
    }
    let handler = exe.u32_at_rva(at, WHAT)?;
    if !exe.section_of(handler).is_some_and(|s| s.is_executable()) {
        return Err(malformed(format!(
            "handler {handler:#x} is in no executable section"
        )));
    }
    // The handler RVA was read inside one section, so this cannot overflow.
    Ok(Tail::Handler {
        handler,
        data: at + HANDLER_SIZE,
    })
}

fn malformed(detail: String) -> LoadError {
    malformed_in(WHAT, detail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testpe::{self, put16, put32, TestPe};

    /// Unwind codes as slots: (prolog offset, op, op info).
    const fn code(offset: u8, operation: u8, info: u8) -> u16 {
        offset as u16 | (operation as u16) << 8 | (info as u16) << 12
    }
    const RBX: u8 = 3;
    const RBP: u8 = 5;

    /// The test file with the pdata tables, and an UNWIND_INFO built from
    /// `header` (version | flags << 3, prolog size, frame byte), `slots`
    /// and `tail` at [`testpe::UNWIND_SCRATCH`].
    fn with_info(header: [u8; 3], slots: &[u16], tail: &[u8]) -> Vec<u8> {
        let mut f = TestPe::new().with_imports().with_pdata().build();
        let at = testpe::rdata_file(testpe::UNWIND_SCRATCH);
        f[at] = header[0];
        f[at + 1] = header[1];
        f[at + 2] = slots.len() as u8;
        f[at + 3] = header[2];
        for (i, s) in slots.iter().enumerate() {
            f[at + 4 + 2 * i..][..2].copy_from_slice(&s.to_le_bytes());
        }
        let tail_at = at + 4 + 2 * slots.len().next_multiple_of(2);
        f[tail_at..tail_at + tail.len()].copy_from_slice(tail);
        f
    }

    fn parse_scratch(f: &[u8]) -> Result<UnwindInfo, LoadError> {
        let exe = Executable::parse(f).unwrap();
        parse(&exe, testpe::rdata_rva(testpe::UNWIND_SCRATCH))
    }

    fn scratch_err(header: [u8; 3], slots: &[u16]) -> String {
        parse_scratch(&with_info(header, slots, &[]))
            .unwrap_err()
            .to_string()
    }

    const V1: u8 = 1;
    const V2: u8 = 2;

    #[test]
    fn parses_the_test_file_infos() {
        let file = TestPe::new().with_imports().with_pdata().build();
        let exe = Executable::parse(&file).unwrap();
        let [plain, handled, chained] = TestPe::functions();
        let info = parse(&exe, plain.unwind_info).unwrap();
        assert_eq!(info.version, 1);
        assert_eq!(info.prolog_size, 5);
        assert_eq!(
            info.codes,
            [
                UnwindCode {
                    prolog_offset: 5,
                    op: UnwindOp::AllocSmall { size: 0x28 }
                },
                UnwindCode {
                    prolog_offset: 1,
                    op: UnwindOp::PushNonvol { register: RBX }
                },
            ]
        );
        assert_eq!(info.tail, Tail::None);

        let info = parse(&exe, handled.unwind_info).unwrap();
        assert_eq!(info.flags, flag::ANY_HANDLER);
        assert_eq!(
            info.tail,
            Tail::Handler {
                handler: TestPe::HANDLER_THUNK_RVA,
                data: handled.unwind_info + field::CODES + 2 * CODE_SIZE + HANDLER_SIZE,
            }
        );

        let info = parse(&exe, chained.unwind_info).unwrap();
        assert_eq!(info.tail, Tail::Chained(plain));
    }

    #[test]
    fn census_counts_versions_chains_and_handlers() {
        let file = TestPe::new().with_imports().with_pdata().build();
        let exe = Executable::parse(&file).unwrap();
        let c = census(&exe, &exe.functions, MAX_CHAIN_DEPTH).unwrap();
        assert_eq!(c.functions, 3);
        assert_eq!(c.versions, BTreeMap::from([(1, 3)]));
        assert_eq!(c.chained, 1);
        assert_eq!(c.chained_to_handler, 0);
        assert_eq!(c.handlers, BTreeMap::from([(TestPe::HANDLER_THUNK_RVA, 1)]));
        assert_eq!(c.with_handler(), 1);
        assert_eq!((c.exception_handlers, c.termination_handlers), (1, 1));
        assert_eq!(c.with_epilogs, 0);
        // The chained function's parent is the plain function's info.
        assert_eq!(c.unwind_infos, 3);
    }

    #[test]
    fn census_splits_exception_and_termination_handlers() {
        for (handler_flag, split) in [
            (flag::EXCEPTION_HANDLER, (1, 0)),
            (flag::TERMINATION_HANDLER, (0, 1)),
        ] {
            let mut f = TestPe::new().with_imports().with_pdata().build();
            f[testpe::rdata_file(testpe::UNWIND_HANDLER)] = V1 | handler_flag << FLAGS_SHIFT;
            let exe = Executable::parse(&f).unwrap();
            let c = census(&exe, &exe.functions, MAX_CHAIN_DEPTH).unwrap();
            assert_eq!(c.with_handler(), 1, "{handler_flag}");
            assert_eq!(
                (c.exception_handlers, c.termination_handlers),
                split,
                "{handler_flag}"
            );
        }
    }

    /// The test file with function 0's info rewritten as version 2 with
    /// `epilogs` before its two prolog codes.
    fn with_version_2_plain(epilogs: &[u16]) -> Vec<u8> {
        let mut f = TestPe::new().with_imports().with_pdata().build();
        let at = testpe::rdata_file(testpe::UNWIND_PLAIN);
        let codes = at + field::CODES as usize;
        let prolog = [code(5, op::ALLOC_SMALL, 4), code(1, op::PUSH_NONVOL, RBX)];
        let slots: Vec<u16> = epilogs.iter().chain(&prolog).copied().collect();
        f[at] = V2;
        f[at + field::CODE_COUNT] = slots.len() as u8;
        for (i, slot) in slots.iter().enumerate() {
            put16(&mut f, codes + i * CODE_SIZE as usize, *slot);
        }
        f
    }

    #[test]
    fn census_counts_version_2_epilogs() {
        // One 1-byte epilog at the end of function 0.
        let f = with_version_2_plain(&[code(1, op::EPILOG, EPILOG_AT_END)]);
        let exe = Executable::parse(&f).unwrap();
        let c = census(&exe, &exe.functions, MAX_CHAIN_DEPTH).unwrap();
        assert_eq!(c.versions, BTreeMap::from([(1, 2), (2, 1)]));
        assert_eq!(c.with_epilogs, 1);
    }

    #[test]
    fn epilogs_must_lie_inside_the_function() {
        // Function 0 is 0x10 bytes: an epilog 0x10 bytes before its end
        // starts at its first byte; 0x11 bytes is before it.
        let [plain, _, chained] = TestPe::functions();
        let length = (plain.end - plain.begin) as u8;
        let epilogs = |distance: u8| {
            with_version_2_plain(&[
                code(2, op::EPILOG, EPILOG_AT_END),
                code(distance, op::EPILOG, 0),
            ])
        };
        let f = epilogs(length);
        let exe = Executable::parse(&f).unwrap();
        assert!(census(&exe, &exe.functions, MAX_CHAIN_DEPTH).is_ok());
        let f = epilogs(length + 1);
        let exe = Executable::parse(&f).unwrap();
        let e = census(&exe, &exe.functions, MAX_CHAIN_DEPTH)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!("function {:#x}", plain.begin))
                && e.contains("starts before the function"),
            "{e}"
        );
        // The chained function's parent entry is checked too: here it
        // names only the first 8 bytes of function 0.
        let mut f = epilogs(length);
        let parent = testpe::rdata_file(testpe::UNWIND_CHAINED) + field::CODES as usize;
        put32(&mut f, parent + entry_field::END, plain.begin + 8);
        let exe = Executable::parse(&f).unwrap();
        let e = census(&exe, &exe.functions, MAX_CHAIN_DEPTH)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!("function {:#x}", chained.begin))
                && e.contains("chained parent")
                && e.contains("starts before the function"),
            "{e}"
        );
    }

    /// Writes `count` chained infos at the start of
    /// [`testpe::UNWIND_SCRATCH`], each the parent of the one before, the
    /// last chained to function 0. Returns their RVAs, first to last.
    fn scratch_chain(f: &mut [u8], count: u32) -> Vec<u32> {
        const CHAINED_INFO_SIZE: u32 = field::CODES + entry_field::ENTRY_SIZE as u32;
        let [plain, ..] = TestPe::functions();
        let rvas: Vec<u32> = (0..count)
            .map(|i| testpe::rdata_rva(testpe::UNWIND_SCRATCH + i * CHAINED_INFO_SIZE))
            .collect();
        for (i, &rva) in rvas.iter().enumerate() {
            let at = testpe::rdata_file(rva - TestPe::RDATA_RVA);
            f[at] = V1 | flag::CHAINED << FLAGS_SHIFT;
            let parent = RuntimeFunction {
                unwind_info: rvas.get(i + 1).copied().unwrap_or(plain.unwind_info),
                ..plain
            };
            put_entry(f, at + field::CODES as usize, &parent);
        }
        rvas
    }

    fn put_entry(f: &mut [u8], at: usize, e: &RuntimeFunction) {
        put32(f, at + entry_field::BEGIN, e.begin);
        put32(f, at + entry_field::END, e.end);
        put32(f, at + entry_field::UNWIND_INFO, e.unwind_info);
    }

    #[test]
    fn census_parses_each_shared_info_once() {
        // Many functions share one 4-link chain: each of its 5 infos is
        // parsed once, not once per function.
        const SHARERS: usize = 10_000;
        let mut f = TestPe::new().with_imports().with_pdata().build();
        let rvas = scratch_chain(&mut f, 4);
        let exe = Executable::parse(&f).unwrap();
        let [_, _, last] = TestPe::functions();
        let sharer = RuntimeFunction {
            unwind_info: rvas[0],
            ..last
        };
        let c = census(&exe, &vec![sharer; SHARERS], MAX_CHAIN_DEPTH).unwrap();
        assert_eq!((c.functions, c.chained), (SHARERS, SHARERS));
        assert_eq!(c.unwind_infos, rvas.len() + 1);
    }

    #[test]
    fn chain_depth_counts_links_already_resolved() {
        let mut f = TestPe::new().with_imports().with_pdata().build();
        let rvas = scratch_chain(&mut f, 4);
        let exe = Executable::parse(&f).unwrap();
        let [_, _, last] = TestPe::functions();
        let via = |rva: u32| RuntimeFunction {
            unwind_info: rva,
            ..last
        };
        assert!(census(&exe, &[via(rvas[0])], 4).is_ok());
        let e = census(&exe, &[via(rvas[0])], 3).unwrap_err().to_string();
        assert!(e.contains("longer than 3 links"), "{e}");
        // The 3-link chain from the second info is resolved first; the
        // first info adds a fourth link on top of it.
        let e = census(&exe, &[via(rvas[1]), via(rvas[0])], 3)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("longer than 3 links") && e.contains(&format!("function {:#x}", last.begin)),
            "{e}"
        );
    }

    #[test]
    fn census_counts_a_chain_to_a_handler() {
        // The chained function's parent becomes the function with a handler.
        let [_, handled, _] = TestPe::functions();
        let mut f = TestPe::new().with_imports().with_pdata().build();
        let parent = testpe::rdata_file(testpe::UNWIND_CHAINED) + field::CODES as usize;
        put_entry(&mut f, parent, &handled);
        let exe = Executable::parse(&f).unwrap();
        let c = census(&exe, &exe.functions, MAX_CHAIN_DEPTH).unwrap();
        assert_eq!(
            (c.chained, c.chained_to_handler, c.with_handler()),
            (1, 1, 1)
        );
    }

    #[test]
    fn census_names_the_function_on_error() {
        let [plain, ..] = TestPe::functions();
        let mut f = TestPe::new().with_pdata().build();
        f[testpe::rdata_file(testpe::UNWIND_PLAIN)] = 3;
        let exe = Executable::parse(&f).unwrap();
        let e = census(&exe, &exe.functions, MAX_CHAIN_DEPTH)
            .unwrap_err()
            .to_string();
        assert!(e.contains(&format!("function {:#x}", plain.begin)), "{e}");
    }

    #[test]
    fn decodes_every_operation() {
        let slots = [
            code(30, op::PUSH_MACHFRAME, 1),
            code(29, op::SAVE_XMM128_FAR, 6),
            0x0010,
            0x0001,
            code(25, op::SAVE_XMM128, 7),
            3,
            code(20, op::SAVE_NONVOL_FAR, RBX),
            0x0008,
            0x0002,
            code(16, op::SAVE_NONVOL, RBP),
            4,
            code(12, op::ALLOC_LARGE, 1),
            0x0000,
            0x0001,
            code(8, op::ALLOC_LARGE, 0),
            0x0200,
            code(4, op::SET_FPREG, 0),
            code(2, op::ALLOC_SMALL, 15),
            code(1, op::PUSH_NONVOL, RBP),
        ];
        // Frame register rbp at rsp + 0x20.
        let frame = 2 << 4 | RBP;
        let info = parse_scratch(&with_info([V1, 30, frame], &slots, &[])).unwrap();
        assert_eq!(
            info.frame,
            Some(FramePointer {
                register: RBP,
                offset: 0x20
            })
        );
        let ops: Vec<_> = info.codes.iter().map(|c| c.op).collect();
        assert_eq!(
            ops,
            [
                UnwindOp::PushMachineFrame { error_code: true },
                UnwindOp::SaveXmm128 {
                    register: 6,
                    offset: 0x1_0010
                },
                UnwindOp::SaveXmm128 {
                    register: 7,
                    offset: 0x30
                },
                UnwindOp::SaveNonvol {
                    register: RBX,
                    offset: 0x2_0008
                },
                UnwindOp::SaveNonvol {
                    register: RBP,
                    offset: 0x20
                },
                UnwindOp::AllocLarge { size: 0x1_0000 },
                UnwindOp::AllocLarge { size: 0x1000 },
                UnwindOp::SetFramePointer,
                UnwindOp::AllocSmall { size: 0x80 },
                UnwindOp::PushNonvol { register: RBP },
            ]
        );
    }

    #[test]
    fn multi_slot_codes_must_fit_the_array() {
        for (operation, info, needs) in [
            (op::ALLOC_LARGE, 0, 1),
            (op::ALLOC_LARGE, 1, 2),
            (op::SAVE_NONVOL, RBX, 1),
            (op::SAVE_NONVOL_FAR, RBX, 2),
            (op::SAVE_XMM128, 6, 1),
            (op::SAVE_XMM128_FAR, 6, 2),
        ] {
            // One slot short of what the code needs.
            let mut slots = vec![code(4, operation, info)];
            slots.extend(std::iter::repeat(1).take(needs - 1));
            let e = scratch_err([V1, 4, 0], &slots);
            assert!(
                e.contains(&format!("needs {needs} more slot(s)")),
                "op {operation}: {e}"
            );
            slots.push(1);
            assert!(parse_scratch(&with_info([V1, 4, 0], &slots, &[])).is_ok());
        }
    }

    #[test]
    fn unknown_versions_are_unsupported() {
        for version in [0, 3, 7] {
            let f = with_info([version, 0, 0], &[], &[]);
            let e = parse_scratch(&f).unwrap_err();
            assert!(
                matches!(e, LoadError::Unsupported { what: WHAT, .. })
                    && e.to_string().contains(&format!("version {version}")),
                "{e}"
            );
        }
    }

    #[test]
    fn undefined_operations_are_refused() {
        // 7 and 11..=15 are never defined; 6 only from version 2.
        for operation in [7, 11, 15, op::EPILOG] {
            let e = scratch_err([V1, 4, 0], &[code(4, operation, 0), 0]);
            assert!(
                e.contains("is not defined in version 1"),
                "{operation}: {e}"
            );
        }
    }

    #[test]
    fn bad_op_infos_are_refused() {
        let e = scratch_err([V1, 4, 0], &[code(4, op::ALLOC_LARGE, 2), 0, 0]);
        assert!(e.contains("large allocation with op info 2"), "{e}");
        let e = scratch_err([V1, 4, 0], &[code(4, op::PUSH_MACHFRAME, 2)]);
        assert!(e.contains("machine frame with op info 2"), "{e}");
    }

    #[test]
    fn frame_pointer_code_needs_a_frame_register() {
        let e = scratch_err([V1, 4, 0], &[code(4, op::SET_FPREG, 0)]);
        assert!(e.contains("frame register the header does not name"), "{e}");
    }

    #[test]
    fn codes_past_the_prolog_are_refused() {
        let e = scratch_err([V1, 3, 0], &[code(4, op::PUSH_NONVOL, RBX)]);
        assert!(e.contains("past the 3-byte prolog"), "{e}");
        assert!(parse_scratch(&with_info(
            [V1, 4, 0],
            &[code(4, op::PUSH_NONVOL, RBX)],
            &[]
        ))
        .is_ok());
    }

    #[test]
    fn version_2_lists_epilogs() {
        // Size 3 with an epilog at the end, one 0x123 bytes before the end,
        // and a padding descriptor.
        let slots = [
            code(3, op::EPILOG, EPILOG_AT_END),
            code(0x23, op::EPILOG, 0x1),
            code(0, op::EPILOG, 0),
            code(1, op::PUSH_NONVOL, RBX),
        ];
        let info = parse_scratch(&with_info([V2, 1, 0], &slots, &[])).unwrap();
        assert_eq!(info.epilog_size, Some(3));
        assert_eq!(info.epilogs, [3, 0x123]);
        assert_eq!(info.codes.len(), 1);
        // Epilog descriptors are not prolog codes: offset 0x23 is past the
        // 1-byte prolog and still accepted.
    }

    #[test]
    fn version_2_epilogs_come_before_the_prolog_codes() {
        let e = scratch_err(
            [V2, 1, 0],
            &[
                code(2, op::EPILOG, EPILOG_AT_END),
                code(1, op::PUSH_NONVOL, RBX),
                code(0, op::EPILOG, 0),
            ],
        );
        assert!(
            e.contains("code 2: epilog descriptor after the prolog codes"),
            "{e}"
        );
    }

    #[test]
    fn version_2_epilogs_fit_before_the_end() {
        // A 4-byte epilog cannot start 3 bytes before the end; 4 is fine.
        let e = scratch_err(
            [V2, 0, 0],
            &[code(4, op::EPILOG, EPILOG_AT_END), code(3, op::EPILOG, 0)],
        );
        assert!(e.contains("shorter than the 4-byte epilog"), "{e}");
        let f = with_info(
            [V2, 0, 0],
            &[code(4, op::EPILOG, EPILOG_AT_END), code(4, op::EPILOG, 0)],
            &[],
        );
        assert_eq!(parse_scratch(&f).unwrap().epilogs, [4, 4]);
    }

    #[test]
    fn version_2_first_descriptor_without_end_flag_lists_no_epilog() {
        let slots = [code(4, op::EPILOG, 0), code(0x40, op::EPILOG, 0)];
        let info = parse_scratch(&with_info([V2, 0, 0], &slots, &[])).unwrap();
        assert_eq!((info.epilog_size, info.epilogs), (Some(4), vec![0x40]));
    }

    #[test]
    fn unknown_flags_and_handler_with_parent_are_refused() {
        let e = scratch_err([V1 | 0x8 << FLAGS_SHIFT, 0, 0], &[]);
        assert!(e.contains("unknown flags 0x8"), "{e}");
        let both = V1 | (flag::CHAINED | flag::EXCEPTION_HANDLER) << FLAGS_SHIFT;
        let e = scratch_err([both, 0, 0], &[]);
        assert!(e.contains("both a handler and a parent"), "{e}");
    }

    #[test]
    fn handler_must_be_in_code() {
        let handled = V1 | flag::EXCEPTION_HANDLER << FLAGS_SHIFT;
        let in_data = TestPe::DATA_RVA.to_le_bytes();
        let e = parse_scratch(&with_info([handled, 0, 0], &[], &in_data))
            .unwrap_err()
            .to_string();
        assert!(e.contains("in no executable section"), "{e}");
        let in_text = TestPe::TEXT_RVA.to_le_bytes();
        let info = parse_scratch(&with_info([handled, 0, 0], &[code(0, 0, 0)], &in_text)).unwrap();
        // One code, padded to two slots, then the handler and its data.
        let at = testpe::rdata_rva(testpe::UNWIND_SCRATCH);
        assert_eq!(
            info.tail,
            Tail::Handler {
                handler: TestPe::TEXT_RVA,
                data: at + 4 + 4 + 4
            }
        );
    }

    #[test]
    fn chained_parent_is_checked() {
        let chained = V1 | flag::CHAINED << FLAGS_SHIFT;
        // A parent with an empty range.
        let mut parent = [0u8; 12];
        parent[..4].copy_from_slice(&TestPe::TEXT_RVA.to_le_bytes());
        parent[4..8].copy_from_slice(&TestPe::TEXT_RVA.to_le_bytes());
        let e = parse_scratch(&with_info([chained, 0, 0], &[], &parent))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("chained parent") && e.contains("not before its end"),
            "{e}"
        );
    }

    #[test]
    fn header_codes_and_tail_must_be_in_the_section() {
        let end = testpe::RDATA_SIZE;
        // An info at `at` with header byte 0 `first` and `count` codes.
        let err_at = |at: u32, first: u8, count: u8| {
            let mut f = TestPe::new().with_pdata().build();
            f[testpe::rdata_file(at)] = first;
            f[testpe::rdata_file(at) + field::CODE_COUNT] = count;
            let exe = Executable::parse(&f).unwrap();
            parse(&exe, testpe::rdata_rva(at)).unwrap_err().to_string()
        };
        // A header straddling the end of .rdata.
        let e = err_at(end - 2, V1, 0);
        assert!(e.contains("run past the end of its section"), "{e}");
        // Codes, then a handler RVA, after a header that ends .rdata.
        let e = err_at(end - 4, V1, 2);
        assert!(e.contains("is in no section"), "{e}");
        let e = err_at(end - 4, V1 | flag::EXCEPTION_HANDLER << FLAGS_SHIFT, 0);
        assert!(e.contains("is in no section"), "{e}");
    }

    #[test]
    fn chain_depth_is_capped() {
        // The chained function's info names itself as its parent: a loop.
        let [_, _, chained] = TestPe::functions();
        let mut f = TestPe::new().with_pdata().build();
        let parent = testpe::rdata_file(testpe::UNWIND_CHAINED) + field::CODES as usize;
        put32(
            &mut f,
            parent + entry_field::UNWIND_INFO,
            chained.unwind_info,
        );
        let exe = Executable::parse(&f).unwrap();
        let e = census(&exe, &exe.functions, MAX_CHAIN_DEPTH)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!("longer than {MAX_CHAIN_DEPTH} links")),
            "{e}"
        );
        // The loop is refused once it has taken more than the cap's links,
        // after one parse per link plus the first.
        let mut resolver = Resolver::new(&exe, MAX_CHAIN_DEPTH);
        assert!(resolver.resolve(chained.unwind_info).is_err());
        assert_eq!(resolver.parsed, MAX_CHAIN_DEPTH as usize + 1);
        // The test file's one link passes a cap of 1 and fails a cap of 0.
        let file = TestPe::new().with_pdata().build();
        let exe = Executable::parse(&file).unwrap();
        assert!(census(&exe, &exe.functions, 1).is_ok());
        let e = census(&exe, &exe.functions, 0).unwrap_err().to_string();
        assert!(e.contains("longer than 0 links"), "{e}");
    }
}
