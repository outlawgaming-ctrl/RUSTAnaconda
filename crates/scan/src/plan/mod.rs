//! The per-title patch plan (§5 step 1, PR 4 of the step 1 design): the
//! only ahead-of-time output. [`build`] makes it from a [`crate::Scan`];
//! `anaconda-native` applies it to the mapped image before page protection
//! is set, checking each patch's `expect` bytes first.
//!
//! It covers:
//! - **the TLS rewrite**: every `gs:[0x58]` (`ThreadLocalStoragePointer`)
//!   site in absolute form gets its displacement rewritten to the TEB's
//!   inline `TlsSlots[i]` (`0x1480 + 8 * i`, `i < 64`), the same length.
//!   The plan holds the site and the [`TlsSlotRule`]; the host's slot index
//!   `i` comes from `TlsAlloc` at start, so apply computes the bytes.
//! - **instructions the host CPU lacks**: an exact replacement
//!   ([`crate::routine`]) in place, or a routine in the patch island behind
//!   a `jmp rel32`, or, where 5 bytes cannot be had safely, an `int3`
//!   from which the patch-site handler (`anaconda-native`, PR 5 of the
//!   step 1 design) sends rip to the same routine in the island.
//!
//! A site shorter than the jump borrows the whole instructions after it,
//! which the island runs after the routine. That is safe only if no
//! control arrives inside the borrowed bytes and they run the same from
//! the island, so the planner borrows only:
//! - instructions that cannot fault (general registers and immediates,
//!   no memory, no `div`, nothing privileged): no unwind data covers the
//!   island;
//! - before the next byte the walk saw any branch, table, seed or `lea`
//!   name, and clear of relocations, the prolog and version 2 epilogs;
//! - in code the walk sees every entry to: a function with no exception
//!   or termination handler (whose `__except` and `catch` continuations
//!   the unwinder enters unseen) and no indirect jump the walk could not
//!   resolve in it or its chained parts, or, for code with no exception
//!   table entry, in the gap between the entries around it. A `jmp` with
//!   REX.W is a tail call out of its function by the x64 unwind
//!   convention, and does not count.
//!
//! Elsewhere such a site becomes a trap.
//!
//! A site found only by the linear sweep may be data decoded as code, and
//! a DVRT fix-up, which marks only calls and jumps, cannot confirm it. The
//! planner refuses such a site, except a `gs:[0x58]` TLS rewrite: left
//! alone, that read gets the wrong TLS block, and its rewrite changes only
//! the displacement, keeping the length, so it is planned with
//! [`Patch::sweep_only`] set and apply counts it as an escape hatch
//! (coding rule 21). Such a read is still refused when its bytes run into
//! an instruction decoded before it ([`Reason::OverlapsDecoded`]): the two
//! decodings cannot both be code, and the rewrite could change the
//! other's bytes. Every site, sweep-only or not, is refused when its
//! patch would touch a prolog (`SizeOfProlog`) or a version 2 epilog, or
//! its bytes hold a base relocation. Every refusal is listed with its
//! reason, and a plan with any refusal is a loud error
//! ([`PlanError::Refused`]): each refused site is one the run would get
//! wrong, never one to drop silently.
//!
//! The plan describes the player's own executable. It is stored as JSON in
//! `$ANACONDA_WORK/<sha256>/` and never committed (DATA-RULES.md).

mod build;
mod summary;

pub use build::{build, exe_sha256};
pub use summary::render;

use crate::isa::HostIsa;
use crate::routine::routine_for;
use crate::teb::offset::{TLS_POINTER, TLS_SLOTS, TLS_SLOTS_SIZE};
use iced_x86::{CpuidFeature, Decoder, DecoderOptions, Register};
use serde::{Deserialize, Serialize};
use std::fmt;

/// The plan file's format version; a plan of another version is refused.
/// Version 2 added [`Patch::sweep_only`].
pub const FORMAT: u32 = 2;
/// The plan's file name in `$ANACONDA_WORK/<sha256>/`.
pub const FILE_NAME: &str = "patch-plan.json";
/// Island routines start on this boundary.
pub const ISLAND_ALIGN: usize = 16;
/// The x86-64 base page: the island takes whole pages of the arena.
pub const PAGE_SIZE: usize = 0x1000;
/// Bytes of a TEB slot.
const SLOT_SIZE: u32 = 8;
/// `int3`: the first byte of a trap patch.
pub const INT3: u8 = 0xcc;
/// Decode as the console's (AMD) CPU does, like the walk.
const DECODER_OPTIONS: u32 = DecoderOptions::AMD;
const BITNESS: u32 = 64;
/// Bytes of the widest displacement, a moffs64.
const WIDEST_DISP: usize = 8;

/// Where the displacement of `bytes` lies, as (offset, size), when they
/// are exactly one instruction reading or writing `gs:[0x58]` (the TLS
/// pointer) by absolute address: no base or index register.
pub(crate) fn tls_displacement(bytes: &[u8]) -> Option<(u8, u8)> {
    let mut d = Decoder::new(BITNESS, bytes, DECODER_OPTIONS);
    let i = d.decode();
    let absolute = i.memory_base() == Register::None && i.memory_index() == Register::None;
    if i.is_invalid() || i.len() != bytes.len() || i.segment_prefix() != Register::GS || !absolute {
        return None;
    }
    let offsets = d.get_constant_offsets(&i);
    let (at, size) = (offsets.displacement_offset(), offsets.displacement_size());
    let mut wide = [0u8; WIDEST_DISP];
    wide.get_mut(..size)?
        .copy_from_slice(bytes.get(at..at + size)?);
    // Both lie inside an instruction of at most 15 bytes.
    (u64::from_le_bytes(wide) == u64::from(TLS_POINTER)).then_some((at as u8, size as u8))
}

/// Where the TLS rewrite points `gs:[0x58]` sites: the TEB's inline
/// `TlsSlots` array.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TlsSlotRule {
    /// TEB offset of slot 0.
    pub first_slot: u32,
    /// Bytes per slot.
    pub slot_size: u32,
    /// Slots inline in the TEB; a `TlsAlloc` index at or past this lives
    /// in `TlsExpansionSlots`, which no displacement can name.
    pub slots: u32,
}

impl TlsSlotRule {
    /// The x64 TEB's inline slots: `0x1480 + 8 * i` for `i < 64`.
    pub const TEB_INLINE: TlsSlotRule = TlsSlotRule {
        first_slot: TLS_SLOTS,
        slot_size: SLOT_SIZE,
        slots: TLS_SLOTS_SIZE / SLOT_SIZE,
    };

    /// The slot `index`, if the rule has it.
    pub fn slot(&self, index: u32) -> Result<TlsSlot, SlotOutOfRange> {
        if index < self.slots {
            Ok(TlsSlot(index))
        } else {
            Err(SlotOutOfRange {
                index,
                slots: self.slots,
            })
        }
    }

    /// The TEB offset of `slot`. The rule's own numbers are small, so this
    /// cannot overflow for a slot it made.
    pub fn offset(&self, slot: TlsSlot) -> u32 {
        self.first_slot + self.slot_size * slot.0
    }
}

/// A TLS slot index a [`TlsSlotRule`] accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlsSlot(u32);

impl TlsSlot {
    /// The `TlsAlloc` index.
    pub fn index(self) -> u32 {
        self.0
    }
}

/// A TLS slot index past the TEB's inline slots: the run refuses loudly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotOutOfRange {
    /// The index asked for.
    pub index: u32,
    /// Slots the rule has.
    pub slots: u32,
}

impl fmt::Display for SlotOutOfRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TLS slot {} is not one of the TEB's {} inline slots; the TLS rewrite cannot name it",
            self.index, self.slots
        )
    }
}

impl std::error::Error for SlotOutOfRange {}

/// What a patch writes, and how apply finishes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PatchKind {
    /// `replace` is written over `expect` as it is (same length).
    InPlace,
    /// `replace` is `expect`; apply sets its `disp_size`-byte displacement
    /// at `disp_offset` to the TEB offset of the run's TLS slot.
    TlsSlot {
        /// Offset of the displacement in the instruction.
        disp_offset: u8,
        /// Bytes of the displacement: 4, or 8 for a moffs64.
        disp_size: u8,
    },
    /// `replace` is a routine for the island, then copies of the whole
    /// instructions after the site that the jump covers (`expect` past
    /// `site_len`). Apply puts a `jmp rel32` to the routine at the site,
    /// `int3` over the rest of `expect`, and a jump back to the end of
    /// `expect` after the routine.
    Island {
        /// Bytes of the instruction the routine replaces.
        site_len: u8,
    },
    /// `replace` is `int3` then the rest of `expect`, which is the one
    /// instruction. Apply puts the routine built from `expect`
    /// ([`crate::routine::routine_for`]) in the island with a jump back to
    /// the end of `expect`, and the patch-site handler (PR 5 of the step 1
    /// design) sends rip from the `int3` to that routine.
    Trap,
}

/// One change to the image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Patch {
    /// RVA of the first byte.
    pub rva: u32,
    /// The bytes the image must hold there before the patch.
    #[serde(with = "hex_bytes")]
    pub expect: Vec<u8>,
    /// What replaces them; see [`PatchKind`].
    #[serde(with = "hex_bytes")]
    pub replace: Vec<u8>,
    /// How apply uses `replace`.
    pub kind: PatchKind,
    /// The site was found only by the linear sweep, so its bytes may be
    /// data decoded as code and the patch could change data: an escape
    /// hatch, counted at apply. Only a [`PatchKind::TlsSlot`] rewrite may
    /// rest on the sweep alone. Required: a plan without it is not one
    /// of this format ([`PatchPlan::from_json`] reads the format first).
    pub sweep_only: bool,
}

impl Patch {
    /// RVA just past the bytes the patch changes in the image.
    pub fn end(&self) -> u64 {
        u64::from(self.rva) + self.expect.len() as u64
    }

    /// The bytes a [`PatchKind::TlsSlot`] patch writes for `slot` under
    /// `rule`; `None` for other kinds.
    pub fn tls_bytes(&self, rule: &TlsSlotRule, slot: TlsSlot) -> Option<Vec<u8>> {
        let PatchKind::TlsSlot {
            disp_offset,
            disp_size,
        } = self.kind
        else {
            return None;
        };
        let mut out = self.replace.clone();
        let at = usize::from(disp_offset);
        let offset = u64::from(rule.offset(slot)).to_le_bytes();
        let size = usize::from(disp_size);
        out.get_mut(at..at + size)?.copy_from_slice(&offset[..size]);
        Some(out)
    }

    /// The code this patch puts in the island before its jump back: an
    /// island patch's `replace`, or the routine for a trap's instruction.
    /// `None` for other kinds, and for a trap with no routine (which
    /// [`PatchPlan::validate`] refuses).
    pub fn island_code(&self) -> Option<Vec<u8>> {
        match self.kind {
            PatchKind::Island { .. } => Some(self.replace.clone()),
            PatchKind::Trap => routine_for(&self.expect).ok(),
            _ => None,
        }
    }

    /// Bytes this patch takes in the island: its code and the jump back,
    /// rounded up to [`ISLAND_ALIGN`]. 0 for patches with none.
    pub fn island_bytes(&self) -> usize {
        self.island_code().map_or(0, |code| {
            (code.len() + crate::encode::JMP_REL32_SIZE).next_multiple_of(ISLAND_ALIGN)
        })
    }

    /// Checks the patch's own shape against what apply relies on for its
    /// kind (see [`PatchKind`]).
    fn validate(&self) -> Result<(), String> {
        self.shape()
            .map_err(|why| format!("patch at {:#x}: {why}", self.rva))
    }

    fn shape(&self) -> Result<(), String> {
        let len = self.expect.len();
        if len == 0 {
            return Err("no expected bytes".into());
        }
        if self.sweep_only && !matches!(self.kind, PatchKind::TlsSlot { .. }) {
            return Err(format!(
                "only a TLS rewrite may rest on the sweep alone; this patch is {:?}",
                self.kind
            ));
        }
        let same_length = || {
            if self.replace.len() == len {
                Ok(())
            } else {
                Err(format!("replaces {len} bytes with {}", self.replace.len()))
            }
        };
        match self.kind {
            PatchKind::InPlace => same_length(),
            PatchKind::Trap => {
                same_length()?;
                if self.replace[0] != INT3 {
                    return Err("a trap must start with int3".into());
                }
                routine_for(&self.expect)
                    .map(|_| ())
                    .map_err(|why| format!("a trap's instruction has no routine: {why:?}"))
            }
            PatchKind::TlsSlot {
                disp_offset,
                disp_size,
            } => {
                same_length()?;
                self.tls_shape(disp_offset, disp_size)
            }
            PatchKind::Island { site_len } => self.island_shape(site_len),
        }
    }

    /// A TLS rewrite starts from its own bytes, which must be one
    /// `gs:[0x58]` access with its displacement where the patch says.
    fn tls_shape(&self, disp_offset: u8, disp_size: u8) -> Result<(), String> {
        if self.replace != self.expect {
            return Err("a TLS rewrite's replace must be its expect".into());
        }
        if tls_displacement(&self.expect) != Some((disp_offset, disp_size)) {
            return Err(format!(
                "the expected bytes are not a gs:[{TLS_POINTER:#x}] access with a {disp_size}-byte displacement at {disp_offset}"
            ));
        }
        Ok(())
    }

    /// An island patch covers at least the jump, holds its site, and
    /// replaces it with a routine followed by copies of the bytes it moves.
    fn island_shape(&self, site_len: u8) -> Result<(), String> {
        let len = self.expect.len();
        let site_len = usize::from(site_len);
        if len < crate::encode::JMP_REL32_SIZE {
            return Err(format!(
                "an island patch needs at least {} bytes for its jump; it has {len}",
                crate::encode::JMP_REL32_SIZE
            ));
        }
        if site_len == 0 || site_len > len {
            return Err(format!(
                "its site of {site_len} bytes is not inside its {len} bytes"
            ));
        }
        let moved = &self.expect[site_len..];
        if self.replace.len() <= moved.len() {
            return Err("it has no routine before the bytes it moves".into());
        }
        if !self.replace.ends_with(moved) {
            return Err(format!(
                "its replace does not end with the {} bytes it moves",
                moved.len()
            ));
        }
        Ok(())
    }
}

/// What kind of site was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SiteClass {
    /// A `gs:[0x58]` site the TLS rewrite needs.
    Tls,
    /// A TEB access whose field the plan cannot know or keep.
    Teb,
    /// An instruction the host CPU lacks.
    Isa,
}

/// Why a site was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Reason {
    /// Found only by the linear sweep: the bytes may be data.
    SweepOnly,
    /// Found only by the linear sweep, and its bytes run into an
    /// instruction decoded before it ([`crate::site::TebSite::overlaps_decoded`]):
    /// they decode two ways, so this one may well not be code, and its
    /// rewrite would change bytes of the other.
    OverlapsDecoded,
    /// The patch would touch the prolog of the function starting at
    /// `function`, which the unwinder reads by offset.
    InProlog {
        /// RVA of the function.
        function: u32,
    },
    /// The patch would touch a version 2 epilog of the function starting
    /// at `function`.
    InEpilog {
        /// RVA of the function.
        function: u32,
    },
    /// A base relocation lies inside the bytes: they change with the base.
    Relocated,
    /// `insertq`/`extrq` immediates the APM leaves undefined.
    UndefinedFields {
        /// The field length (1 to 64).
        len: u32,
        /// The bit index.
        index: u32,
    },
    /// The host lacks the instruction and no exact replacement exists.
    NoExactReplacement,
    /// A `gs:[0x58]` read through the TEB's own address, or a write-less,
    /// read-less form (`lea`): no displacement to rewrite.
    TlsNotRewritable,
    /// A TEB access at an offset the design does not list, or whose
    /// offset depends on a register, or through `fs:`.
    UnknownTebAccess,
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Reason::SweepOnly => write!(f, "found only by the sweep"),
            Reason::OverlapsDecoded => {
                write!(f, "found only by the sweep, inside another instruction")
            }
            Reason::InProlog { function } => write!(f, "in the prolog of {function:#x}"),
            Reason::InEpilog { function } => write!(f, "in an epilog of {function:#x}"),
            Reason::Relocated => write!(f, "holds a base relocation"),
            Reason::UndefinedFields { len, index } => {
                write!(f, "field of {len} bits at bit {index} is undefined")
            }
            Reason::NoExactReplacement => write!(f, "no exact replacement"),
            Reason::TlsNotRewritable => {
                write!(f, "TLS pointer use with no displacement to rewrite")
            }
            Reason::UnknownTebAccess => write!(f, "TEB access the plan cannot know"),
        }
    }
}

/// A site the plan needed to patch and could not.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Refusal {
    /// RVA of the instruction.
    pub rva: u32,
    /// Bytes of the instruction.
    pub len: u8,
    /// Its mnemonic, as assemblers write it.
    pub mnemonic: String,
    /// What the site is.
    pub class: SiteClass,
    /// Why it was refused.
    pub reason: Reason,
}

/// The plan for one executable.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchPlan {
    /// [`FORMAT`].
    pub format: u32,
    /// SHA-256 of the executable file, lower-case hex.
    pub exe_sha256: String,
    /// Where TLS sites point.
    pub tls_slot_rule: TlsSlotRule,
    /// Features beyond the baseline that sites left native need: a host
    /// lacking any of them cannot use this plan.
    pub native_features: Vec<String>,
    /// The patches, by RVA, none overlapping.
    pub patches: Vec<Patch>,
    /// The sites refused; a usable plan has none.
    pub refusals: Vec<Refusal>,
}

/// Why a plan could not be made.
#[derive(Debug)]
pub enum PlanError {
    /// The executable could not be read as the plan needs.
    Image(anaconda_loader::LoadError),
    /// Sites the plan must patch were refused. The plan is here, with
    /// every refusal, for the report; it is not usable.
    Refused(Box<PatchPlan>),
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::Image(e) => write!(f, "{e}"),
            PlanError::Refused(plan) => {
                write!(
                    f,
                    "{} site(s) the plan must patch were refused",
                    plan.refusals.len()
                )?;
                if let Some(r) = plan.refusals.first() {
                    write!(
                        f,
                        ", the first {} at {:#x}: {}",
                        r.mnemonic, r.rva, r.reason
                    )?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for PlanError {}

impl From<anaconda_loader::LoadError> for PlanError {
    fn from(e: anaconda_loader::LoadError) -> PlanError {
        PlanError::Image(e)
    }
}

/// Patch counts by kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// TLS slot rewrites.
    pub tls: usize,
    /// Same-length replacements.
    pub in_place: usize,
    /// Jumps to island routines.
    pub island: usize,
    /// Of those, instructions after the site moved into the island.
    pub relocated_bytes: usize,
    /// `int3` traps for the patch-site handler.
    pub trap: usize,
    /// Bytes the island takes, before rounding to pages.
    pub island_bytes: usize,
    /// TLS rewrites whose site only the sweep found
    /// ([`Patch::sweep_only`]): each is a counted escape hatch.
    pub sweep_only: usize,
}

/// The one field every plan format shares, read before the rest.
#[derive(Deserialize)]
struct Versioned {
    format: u32,
}

/// Refuses a plan `format` other than [`FORMAT`].
fn check_format(format: u32) -> Result<(), String> {
    if format != FORMAT {
        return Err(format!(
            "patch plan format {format} is not {FORMAT}; make the plan again"
        ));
    }
    Ok(())
}

impl PatchPlan {
    /// The plan as pretty JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a patch plan always serializes")
    }

    /// A plan read from JSON, checked ([`Self::validate`]). The format is
    /// read and checked first, so a plan of another format is refused for
    /// that, not for the fields it lacks.
    pub fn from_json(text: &str) -> Result<PatchPlan, String> {
        let versioned: Versioned =
            serde_json::from_str(text).map_err(|e| format!("not a patch plan: {e}"))?;
        check_format(versioned.format)?;
        let plan: PatchPlan =
            serde_json::from_str(text).map_err(|e| format!("not a patch plan: {e}"))?;
        plan.validate()?;
        Ok(plan)
    }

    /// Checks what apply relies on: the format, the TLS rule this code
    /// writes, each patch's shape, RVA order with no overlap, and no
    /// refusal.
    pub fn validate(&self) -> Result<(), String> {
        check_format(self.format)?;
        if self.tls_slot_rule != TlsSlotRule::TEB_INLINE {
            return Err(format!(
                "patch plan TLS rule {:?} is not the TEB's inline slots",
                self.tls_slot_rule
            ));
        }
        for p in &self.patches {
            p.validate()?;
        }
        for pair in self.patches.windows(2) {
            if pair[0].end() > u64::from(pair[1].rva) {
                return Err(format!(
                    "patches at {:#x} and {:#x} overlap or are out of order",
                    pair[0].rva, pair[1].rva
                ));
            }
        }
        if let Some(r) = self.refusals.first() {
            return Err(format!(
                "the plan refused {} site(s), the first {} at {:#x}: {}; it cannot be applied",
                self.refusals.len(),
                r.mnemonic,
                r.rva,
                r.reason
            ));
        }
        Ok(())
    }

    /// Checks the plan is for the file with SHA-256 `sha256` and that
    /// `host` runs every site it leaves native.
    pub fn check_for(&self, sha256: &str, host: &HostIsa) -> Result<(), String> {
        if self.exe_sha256 != sha256 {
            return Err(format!(
                "the patch plan is for executable {}, not {sha256}",
                self.exe_sha256
            ));
        }
        let missing: Vec<&str> = self
            .native_features
            .iter()
            .filter(|name| !feature_named(name).is_some_and(|f| host.has(f)))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "this host lacks {} that the patch plan leaves native; make the plan on this host",
                missing.join(", ")
            ));
        }
        Ok(())
    }

    /// RVAs of the sites the TLS rewrite changes, sorted: a fault at one on
    /// a thread the host did not create is a TLS read with no slot.
    pub fn tls_sites(&self) -> Vec<u32> {
        self.patches
            .iter()
            .filter(|p| matches!(p.kind, PatchKind::TlsSlot { .. }))
            .map(|p| p.rva)
            .collect()
    }

    /// RVAs of the trap patches, sorted: the `int3`s the patch-site
    /// handler sends to their island routines.
    pub fn trap_sites(&self) -> Vec<u32> {
        self.patches
            .iter()
            .filter(|p| p.kind == PatchKind::Trap)
            .map(|p| p.rva)
            .collect()
    }

    /// Offsets in the island of each patch's routine (`None` for patches
    /// without one), and the island's size.
    pub fn island_layout(&self) -> (Vec<Option<usize>>, usize) {
        let mut at = 0;
        let offsets = self
            .patches
            .iter()
            .map(|p| {
                let size = p.island_bytes();
                (size > 0).then(|| {
                    let here = at;
                    at += size;
                    here
                })
            })
            .collect();
        (offsets, at)
    }

    /// Bytes the island takes in the arena: its routines, rounded up to
    /// whole pages ([`PAGE_SIZE`]).
    pub fn island_size(&self) -> usize {
        self.island_layout().1.next_multiple_of(PAGE_SIZE)
    }

    /// Patches by kind.
    pub fn counts(&self) -> Counts {
        let mut c = Counts::default();
        for p in &self.patches {
            match p.kind {
                PatchKind::TlsSlot { .. } => c.tls += 1,
                PatchKind::InPlace => c.in_place += 1,
                PatchKind::Island { site_len } => {
                    c.island += 1;
                    c.relocated_bytes += p.expect.len() - usize::from(site_len);
                }
                PatchKind::Trap => c.trap += 1,
            }
            c.island_bytes += p.island_bytes();
            c.sweep_only += usize::from(p.sweep_only);
        }
        c
    }
}

/// The cpuid feature whose debug name is `name`.
fn feature_named(name: &str) -> Option<CpuidFeature> {
    CpuidFeature::values().find(|f| format!("{f:?}") == name)
}

/// The name a plan stores for `feature`.
pub(crate) fn feature_name(feature: CpuidFeature) -> String {
    format!("{feature:?}")
}

/// Byte strings as lower-case hex in JSON, so a plan reads as the bytes.
mod hex_bytes {
    use serde::{Deserialize, Deserializer, Serializer};
    use std::fmt::Write as _;

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&super::hex(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(d)?;
        unhex(&text).map_err(serde::de::Error::custom)
    }

    pub(super) fn to_hex(bytes: &[u8]) -> String {
        bytes.iter().fold(String::new(), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
    }

    fn unhex(text: &str) -> Result<Vec<u8>, String> {
        if text.len() % 2 != 0 {
            return Err(format!("{text:?} is not whole bytes of hex"));
        }
        (0..text.len())
            .step_by(2)
            .map(|i| {
                text.get(i..i + 2)
                    .and_then(|pair| u8::from_str_radix(pair, 16).ok())
                    .ok_or_else(|| format!("{text:?} is not hex"))
            })
            .collect()
    }
}

/// `bytes` as lower-case hex.
pub fn hex(bytes: &[u8]) -> String {
    hex_bytes::to_hex(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tls_patch() -> Patch {
        // mov rax, gs:[0x58]
        let bytes = vec![0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
        Patch {
            rva: 0x1000,
            expect: bytes.clone(),
            replace: bytes,
            kind: PatchKind::TlsSlot {
                disp_offset: 5,
                disp_size: 4,
            },
            sweep_only: false,
        }
    }

    fn plan_with(patches: Vec<Patch>) -> PatchPlan {
        PatchPlan {
            format: FORMAT,
            exe_sha256: "00".repeat(32),
            tls_slot_rule: TlsSlotRule::TEB_INLINE,
            native_features: vec!["ADX".into()],
            patches,
            refusals: Vec::new(),
        }
    }

    #[test]
    fn slots_are_the_teb_inline_array() {
        let rule = TlsSlotRule::TEB_INLINE;
        assert_eq!(rule.offset(rule.slot(0).unwrap()), 0x1480);
        assert_eq!(rule.offset(rule.slot(63).unwrap()), 0x1678);
        let e = rule.slot(64).unwrap_err();
        assert_eq!(
            e,
            SlotOutOfRange {
                index: 64,
                slots: 64
            }
        );
        assert!(e.to_string().contains("64 inline slots"), "{e}");
    }

    #[test]
    fn tls_bytes_keep_the_length_and_set_the_displacement() {
        let rule = TlsSlotRule::TEB_INLINE;
        let p = tls_patch();
        let got = p.tls_bytes(&rule, rule.slot(3).unwrap()).unwrap();
        assert_eq!(got, [0x65, 0x48, 0x8b, 0x04, 0x25, 0x98, 0x14, 0x00, 0x00]);
        let other = Patch {
            kind: PatchKind::InPlace,
            ..tls_patch()
        };
        assert_eq!(other.tls_bytes(&rule, rule.slot(3).unwrap()), None);
    }

    #[test]
    fn a_plan_round_trips_through_json() {
        let island = Patch {
            rva: 0x2000,
            expect: vec![0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x20],
            replace: vec![0x9c, 0x9d],
            kind: PatchKind::Island { site_len: 6 },
            sweep_only: false,
        };
        let trap = Patch {
            rva: 0x3000,
            expect: vec![0x0f, 0x01, 0xfc],
            replace: vec![INT3, 0x01, 0xfc],
            kind: PatchKind::Trap,
            sweep_only: false,
        };
        let mut plan = plan_with(vec![tls_patch(), island, trap]);
        plan.refusals.push(Refusal {
            rva: 0x4000,
            len: 9,
            mnemonic: "mov".into(),
            class: SiteClass::Tls,
            reason: Reason::InProlog { function: 0x3ff0 },
        });
        let text = plan.to_json();
        assert!(
            text.contains("\"expect\": \"65488b042558000000\""),
            "{text}"
        );
        let back: PatchPlan = serde_json::from_str(&text).unwrap();
        assert_eq!(back, plan);
        // A plan with a refusal does not load for applying.
        let e = PatchPlan::from_json(&text).unwrap_err();
        assert!(e.contains("cannot be applied"), "{e}");
        plan.refusals.clear();
        assert_eq!(PatchPlan::from_json(&plan.to_json()).unwrap(), plan);
    }

    /// A plan with [`tls_patch`] changed by `change`.
    fn bad_tls(change: impl FnOnce(&mut Patch)) -> PatchPlan {
        let mut p = tls_patch();
        change(&mut p);
        plan_with(vec![p])
    }

    #[test]
    fn bad_plans_are_refused_with_the_reason() {
        let check = |plan: PatchPlan, want: &str| {
            let e = PatchPlan::from_json(&plan.to_json()).unwrap_err();
            assert!(e.contains(want), "{want:?} not in {e}");
        };
        let mut p = plan_with(vec![tls_patch()]);
        p.format = FORMAT + 1;
        check(p, "format");
        let mut p = plan_with(vec![tls_patch()]);
        p.tls_slot_rule.slots = 1088;
        check(p, "TLS rule");
        check(plan_with(vec![tls_patch(), tls_patch()]), "overlap");
        let empty = Patch {
            expect: Vec::new(),
            replace: Vec::new(),
            kind: PatchKind::InPlace,
            ..tls_patch()
        };
        check(plan_with(vec![empty]), "no expected bytes");
        let mut short = tls_patch();
        short.replace.pop();
        check(plan_with(vec![short]), "replaces 9 bytes with 8");
        let in_place = Patch {
            replace: vec![0x90],
            kind: PatchKind::InPlace,
            ..tls_patch()
        };
        check(plan_with(vec![in_place]), "replaces 9 bytes with 1");
        let trap = Patch {
            kind: PatchKind::Trap,
            ..tls_patch()
        };
        check(plan_with(vec![trap]), "int3");
        let no_routine = Patch {
            replace: [&[INT3][..], &tls_patch().expect[1..]].concat(),
            kind: PatchKind::Trap,
            ..tls_patch()
        };
        check(
            plan_with(vec![no_routine]),
            "a trap's instruction has no routine",
        );
        let short_trap = Patch {
            replace: vec![INT3],
            kind: PatchKind::Trap,
            ..tls_patch()
        };
        check(plan_with(vec![short_trap]), "replaces 9 bytes with 1");
        check(
            bad_tls(|p| p.replace[5] = 0x30),
            "replace must be its expect",
        );
        let not_tls = "not a gs:[0x58] access";
        // The displacement elsewhere, of another size, past the end.
        for (disp_offset, disp_size) in [(4, 4), (5, 2), (6, 4)] {
            let moved = bad_tls(|p| {
                p.kind = PatchKind::TlsSlot {
                    disp_offset,
                    disp_size,
                }
            });
            check(moved, not_tls);
        }
        // gs:[0x30], and gs:[rax+0x58].
        let gs_30 = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00];
        let gs_rax_58 = [0x65, 0x48, 0x8b, 0x80, 0x58, 0x00, 0x00, 0x00];
        for bytes in [&gs_30[..], &gs_rax_58[..]] {
            let other = bad_tls(|p| {
                p.expect = bytes.to_vec();
                p.replace = bytes.to_vec();
                p.kind = PatchKind::TlsSlot {
                    disp_offset: (bytes.len() - 4) as u8,
                    disp_size: 4,
                };
            });
            check(other, not_tls);
        }
        // clzero; mov eax, 1, and a routine (nop) with the mov's copy.
        let covered = vec![0x0f, 0x01, 0xfc, 0xb8, 0x01, 0x00, 0x00, 0x00];
        let island = |site_len: u8, replace: &[u8]| Patch {
            rva: 0,
            expect: covered.clone(),
            replace: replace.to_vec(),
            kind: PatchKind::Island { site_len },
            sweep_only: false,
        };
        let routine_and_copy = [&[0x90][..], &covered[3..]].concat();
        assert_eq!(
            PatchPlan::from_json(&plan_with(vec![island(3, &routine_and_copy)]).to_json())
                .map(|_| ()),
            Ok(())
        );
        let short = Patch {
            expect: covered[..3].to_vec(),
            ..island(3, &[0x90])
        };
        check(plan_with(vec![short]), "at least 5 bytes");
        check(plan_with(vec![island(0, &routine_and_copy)]), "not inside");
        check(plan_with(vec![island(9, &routine_and_copy)]), "not inside");
        check(plan_with(vec![island(3, &covered[3..])]), "no routine");
        check(plan_with(vec![island(3, &[])]), "no routine");
        let mut altered = routine_and_copy.clone();
        altered[2] = 0x02;
        check(
            plan_with(vec![island(3, &altered)]),
            "does not end with the 5 bytes",
        );
        assert!(PatchPlan::from_json("{}")
            .unwrap_err()
            .contains("not a patch plan"));
        let mut odd = plan_with(vec![tls_patch()]).to_json();
        odd = odd.replace("65488b042558000000", "65488b04255800000");
        assert!(PatchPlan::from_json(&odd)
            .unwrap_err()
            .contains("whole bytes"));
    }

    #[test]
    fn a_sweep_only_patch_round_trips_and_counts() {
        let swept = Patch {
            sweep_only: true,
            ..tls_patch()
        };
        let plan = plan_with(vec![swept]);
        let text = plan.to_json();
        assert!(text.contains("\"sweep_only\": true"), "{text}");
        assert_eq!(PatchPlan::from_json(&text).unwrap(), plan);
        assert_eq!(plan.counts().sweep_only, 1);
        assert_eq!(plan_with(vec![tls_patch()]).counts().sweep_only, 0);
    }

    #[test]
    fn a_plan_of_the_format_before_sweep_only_is_refused_for_its_format() {
        // A format 1 plan has no sweep_only field.
        const OLD_FORMAT: u32 = 1;
        let mut value: serde_json::Value =
            serde_json::from_str(&plan_with(vec![tls_patch()]).to_json()).unwrap();
        value["format"] = OLD_FORMAT.into();
        for patch in value["patches"].as_array_mut().unwrap() {
            patch.as_object_mut().unwrap().remove("sweep_only");
        }
        let e = PatchPlan::from_json(&value.to_string()).unwrap_err();
        assert!(e.contains("format 1 is not 2"), "{e}");
    }

    #[test]
    fn a_plan_of_this_format_without_sweep_only_is_not_a_plan() {
        let mut value: serde_json::Value =
            serde_json::from_str(&plan_with(vec![tls_patch()]).to_json()).unwrap();
        for patch in value["patches"].as_array_mut().unwrap() {
            patch.as_object_mut().unwrap().remove("sweep_only");
        }
        let e = PatchPlan::from_json(&value.to_string()).unwrap_err();
        assert!(e.contains("missing field `sweep_only`"), "{e}");
    }

    #[test]
    fn only_a_tls_rewrite_may_be_sweep_only() {
        let in_place = Patch {
            replace: vec![0x90; 9],
            kind: PatchKind::InPlace,
            sweep_only: true,
            ..tls_patch()
        };
        let e = PatchPlan::from_json(&plan_with(vec![in_place]).to_json()).unwrap_err();
        assert!(
            e.contains("only a TLS rewrite may rest on the sweep alone; this patch is InPlace"),
            "{e}"
        );
        let trap = Patch {
            replace: [&[INT3][..], &tls_patch().expect[1..]].concat(),
            kind: PatchKind::Trap,
            sweep_only: true,
            ..tls_patch()
        };
        let e = PatchPlan::from_json(&plan_with(vec![trap]).to_json()).unwrap_err();
        assert!(e.contains("this patch is Trap"), "{e}");
    }

    #[test]
    fn a_plan_is_checked_against_the_file_and_the_host() {
        let plan = plan_with(vec![tls_patch()]);
        let sha = "00".repeat(32);
        let adx = HostIsa::with(&[CpuidFeature::ADX]);
        assert_eq!(plan.check_for(&sha, &adx), Ok(()));
        let e = plan.check_for(&"11".repeat(32), &adx).unwrap_err();
        assert!(e.contains("not 1111"), "{e}");
        let e = plan.check_for(&sha, &HostIsa::default()).unwrap_err();
        assert!(e.contains("lacks ADX"), "{e}");
    }

    #[test]
    fn island_layout_aligns_each_routine() {
        let routine = |rva: u32, len: usize| Patch {
            rva,
            expect: vec![0x90; 6],
            replace: vec![0x90; len],
            kind: PatchKind::Island { site_len: 6 },
            sweep_only: false,
        };
        let plan = plan_with(vec![tls_patch(), routine(0x2000, 11), routine(0x3000, 12)]);
        // 11 + 5 = 16; 12 + 5 = 17, rounded to 32.
        assert_eq!(plan.island_layout(), (vec![None, Some(0), Some(16)], 48));
        assert_eq!(plan.counts().island_bytes, 48);
        assert_eq!(plan.island_size(), PAGE_SIZE);
        assert_eq!(plan_with(vec![tls_patch()]).island_size(), 0);
        assert_eq!(plan.tls_sites(), [0x1000]);
    }

    #[test]
    fn a_trap_takes_its_routine_into_the_island() {
        // `clzero`: its routine and the jump back.
        let clzero = [0x0f, 0x01, 0xfc];
        let trap = Patch {
            rva: 0x2000,
            expect: clzero.to_vec(),
            replace: vec![INT3, 0x01, 0xfc],
            kind: PatchKind::Trap,
            sweep_only: false,
        };
        let routine = crate::routine::routine_for(&clzero).unwrap();
        assert_eq!(trap.island_code(), Some(routine.clone()));
        let size = (routine.len() + crate::encode::JMP_REL32_SIZE).next_multiple_of(ISLAND_ALIGN);
        let plan = plan_with(vec![tls_patch(), trap]);
        assert_eq!(plan.island_layout(), (vec![None, Some(0)], size));
        assert_eq!(plan.trap_sites(), [0x2000]);
        assert_eq!(tls_patch().island_code(), None);
    }
}
