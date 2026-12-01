//! Applying a patch plan ([`anaconda_scan::plan`]) to the mapped image,
//! before any page protection is set.
//!
//! The plan is checked first: it must be for this executable (by SHA-256),
//! usable on this host (every feature it leaves native is present), carry
//! no refusal, and patch only code: each patch inside one executable
//! section's file data (a plan read from disk is untrusted apart from its
//! SHA-256); a plan that rewrites TLS sites needs the run's slot.
//! Then every patch's `expect` bytes are compared with the image (after
//! relocation, so at any base), and only when all of them match is
//! anything written: a mismatch names the RVA and both byte strings, and
//! leaves the image as it was.
//!
//! A patch whose site only the sweep found ([`Patch::sweep_only`]) may
//! change data decoded as code; each one applied is counted as
//! [`Hatch::SweepOnlyPatch`].
//!
//! Island routines go in the patch island, which follows the stub
//! trampolines in the arena right after the image, so every `jmp rel32`
//! reaches (both are well inside ±2 GiB).
//!
//! A trap's routine goes in the island too, with its jump back to the end
//! of the site; the site keeps its `int3`, from which the patch-site
//! handler ([`crate::fault`]) sends rip to the routine.
//!
//! The island has no unwind data. Only `clzero`'s routine can fault there
//! ([`anaconda_scan::routine`]), and such a fault is not the original's:
//! the title's handlers cannot see it. The patch-site handler stops the
//! run naming the site before frame-based dispatch walks on.

use anaconda_loader::Executable;
use anaconda_measure::{Hatch, HatchTally};
use anaconda_scan::encode::{jmp_rel32, JMP_REL32_SIZE};
use anaconda_scan::isa::HostIsa;
use anaconda_scan::plan::{exe_sha256, hex, Counts, Patch, PatchKind, PatchPlan, TlsSlot, INT3};
use std::fmt;

/// What [`crate::load`] needs to patch the image.
#[derive(Clone, Copy, Debug)]
pub struct Patching<'p> {
    /// The executable's plan.
    pub plan: &'p PatchPlan,
    /// The run's TLS slot (`TlsAlloc`), when the plan rewrites TLS sites.
    pub tls_slot: Option<TlsSlot>,
    /// This host's features, which the plan's native sites need.
    pub host: &'p HostIsa,
}

/// Why a plan could not be applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatchError {
    /// The plan is malformed, refused sites, or is for another executable
    /// or host.
    Plan(String),
    /// The plan rewrites TLS sites but no slot was given.
    NoTlsSlot {
        /// TLS sites in the plan.
        sites: usize,
    },
    /// The image does not hold a patch's `expect` bytes.
    Expect {
        /// RVA of the patch.
        rva: u32,
        /// The bytes the plan expects.
        expected: Vec<u8>,
        /// The bytes the image holds.
        found: Vec<u8>,
    },
    /// A patch lies outside the image.
    OutsideImage {
        /// RVA of the patch.
        rva: u32,
    },
    /// A patch is not inside one executable section's file data.
    NotCode {
        /// RVA of the patch.
        rva: u32,
    },
    /// An island routine is out of `jmp rel32` reach of its site.
    OutOfReach {
        /// RVA of the patch.
        rva: u32,
    },
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PatchError::Plan(why) => write!(f, "patch plan: {why}"),
            PatchError::NoTlsSlot { sites } => write!(
                f,
                "patch plan: {sites} TLS site(s) to rewrite but no TLS slot was given"
            ),
            PatchError::Expect {
                rva,
                expected,
                found,
            } => write!(
                f,
                "patch at {rva:#x}: expected {} but the image holds {}",
                hex(expected),
                hex(found)
            ),
            PatchError::OutsideImage { rva } => {
                write!(f, "patch at {rva:#x} lies outside the image")
            }
            PatchError::NotCode { rva } => write!(
                f,
                "patch at {rva:#x} is not inside one executable section's file data"
            ),
            PatchError::OutOfReach { rva } => {
                write!(
                    f,
                    "patch at {rva:#x}: its island routine is out of jmp rel32 reach"
                )
            }
        }
    }
}

impl std::error::Error for PatchError {}

/// What was applied: counts for the banner, and the site lists the fault
/// reporters check.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Applied {
    /// Patches by kind, and how many rest on the sweep alone.
    pub counts: Counts,
    /// RVAs of the rewritten TLS sites, sorted.
    pub tls_sites: Vec<u32>,
    /// RVAs of the trap sites, sorted.
    pub trap_sites: Vec<u32>,
}

/// Checks `patching` against `exe` before anything is reserved.
pub fn check(exe: &Executable, patching: &Patching) -> Result<(), PatchError> {
    let plan = patching.plan;
    plan.validate().map_err(PatchError::Plan)?;
    plan.check_for(&exe_sha256(exe), patching.host)
        .map_err(PatchError::Plan)?;
    if let Some(p) = plan.patches.iter().find(|p| !in_code(exe, p)) {
        return Err(PatchError::NotCode { rva: p.rva });
    }
    let sites = plan.counts().tls;
    if sites > 0 && patching.tls_slot.is_none() {
        return Err(PatchError::NoTlsSlot { sites });
    }
    Ok(())
}

/// Whether `p` lies inside one executable section's file data: not the
/// headers, data, zero fill past the file data, nor two sections.
fn in_code(exe: &Executable, p: &Patch) -> bool {
    exe.section_of(p.rva).is_some_and(|s| {
        s.is_executable()
            && p.end() <= u64::from(s.virtual_address) + u64::from(s.file_backed_size())
    })
}

/// Applies `patching` (already [`check`]ed) to `image`, mapped at
/// `image_base`, laying its routines out in `island` at `island_base`.
/// Works out every write first, so a mismatched `expect` or a routine out
/// of reach leaves both untouched. Once written, each sweep-only patch is
/// counted once as [`Hatch::SweepOnlyPatch`] in `hatches`.
pub fn apply(
    image: &mut [u8],
    image_base: u64,
    island: &mut [u8],
    island_base: u64,
    patching: &Patching,
    hatches: &HatchTally,
) -> Result<Applied, PatchError> {
    let plan = patching.plan;
    let (offsets, island_used) = plan.island_layout();
    if island_used > island.len() {
        return Err(PatchError::Plan(format!(
            "the island needs {island_used:#x} bytes, more than its {:#x}",
            island.len()
        )));
    }
    let mut image_writes = Vec::with_capacity(plan.patches.len());
    let mut island_writes = Vec::new();
    for (p, offset) in plan.patches.iter().zip(offsets) {
        let found = span(image, p.rva, p.expect.len())?;
        if found != p.expect.as_slice() {
            return Err(PatchError::Expect {
                rva: p.rva,
                expected: p.expect.clone(),
                found: found.to_vec(),
            });
        }
        let site_va = image_base + u64::from(p.rva);
        // An island patch's routine and moved bytes, or a trap's routine,
        // with the jump back to the end of `expect`.
        let routine_va = match (p.island_code(), offset) {
            (Some(code), Some(offset)) => {
                let routine_va = island_base + offset as u64;
                let back = jmp_rel32(
                    routine_va + code.len() as u64,
                    site_va + p.expect.len() as u64,
                )
                .ok_or(PatchError::OutOfReach { rva: p.rva })?;
                island_writes.push((offset, [code.as_slice(), &back].concat()));
                Some(routine_va)
            }
            (None, None) => None,
            _ => {
                return Err(PatchError::Plan(format!(
                    "no island room for the patch at {:#x}",
                    p.rva
                )))
            }
        };
        let bytes = match p.kind {
            PatchKind::InPlace | PatchKind::Trap => p.replace.clone(),
            PatchKind::TlsSlot { .. } => {
                let slot = patching.tls_slot.ok_or(PatchError::NoTlsSlot {
                    sites: plan.counts().tls,
                })?;
                p.tls_bytes(&plan.tls_slot_rule, slot)
                    .ok_or_else(|| PatchError::Plan(format!("bad TLS patch at {:#x}", p.rva)))?
            }
            PatchKind::Island { .. } => {
                let routine_va = routine_va.ok_or_else(|| {
                    PatchError::Plan(format!("no island room for the patch at {:#x}", p.rva))
                })?;
                let jump =
                    jmp_rel32(site_va, routine_va).ok_or(PatchError::OutOfReach { rva: p.rva })?;
                let mut site = vec![INT3; p.expect.len()];
                site[..JMP_REL32_SIZE].copy_from_slice(&jump);
                site
            }
        };
        image_writes.push((p.rva as usize, bytes));
    }
    // Every span was checked above, and the island layout fits.
    for (at, bytes) in image_writes {
        image[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    for (at, bytes) in island_writes {
        island[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    for _ in plan.patches.iter().filter(|p| p.sweep_only) {
        hatches.add(Hatch::SweepOnlyPatch);
    }
    Ok(Applied {
        counts: plan.counts(),
        tls_sites: plan.tls_sites(),
        trap_sites: plan.trap_sites(),
    })
}

/// `len` bytes of `image` at `rva`.
fn span(image: &[u8], rva: u32, len: usize) -> Result<&[u8], PatchError> {
    let start = rva as usize;
    start
        .checked_add(len)
        .and_then(|end| image.get(start..end))
        .ok_or(PatchError::OutsideImage { rva })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PAGE_SIZE;
    use anaconda_loader::testpe::TestPe;
    use anaconda_scan::plan::{TlsSlotRule, FORMAT};

    const BASE: u64 = 0x1_4000_0000;
    /// `mov rax, gs:[0x58]` at offset 0x10 of a 0x100-byte image.
    const TLS_RVA: u32 = 0x10;
    const TLS_SITE: [u8; 9] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
    /// `clzero; mov eax, 1` at 0x40.
    const ISLAND_RVA: u32 = 0x40;
    const CLZERO_MOV: [u8; 8] = [0x0f, 0x01, 0xfc, 0xb8, 0x01, 0x00, 0x00, 0x00];

    fn plan(patches: Vec<Patch>) -> PatchPlan {
        PatchPlan {
            format: FORMAT,
            exe_sha256: String::new(),
            tls_slot_rule: TlsSlotRule::TEB_INLINE,
            native_features: Vec::new(),
            patches,
            refusals: Vec::new(),
        }
    }

    fn image() -> Vec<u8> {
        let mut image = vec![INT3; 0x100];
        image[TLS_RVA as usize..][..TLS_SITE.len()].copy_from_slice(&TLS_SITE);
        image[ISLAND_RVA as usize..][..CLZERO_MOV.len()].copy_from_slice(&CLZERO_MOV);
        image
    }

    fn patches() -> Vec<Patch> {
        vec![
            Patch {
                rva: TLS_RVA,
                expect: TLS_SITE.to_vec(),
                replace: TLS_SITE.to_vec(),
                kind: PatchKind::TlsSlot {
                    disp_offset: 5,
                    disp_size: 4,
                },
                sweep_only: false,
            },
            Patch {
                rva: ISLAND_RVA,
                expect: CLZERO_MOV.to_vec(),
                // A stand-in routine (`nop`) and the moved `mov eax, 1`.
                replace: [&[0x90][..], &CLZERO_MOV[3..]].concat(),
                kind: PatchKind::Island { site_len: 3 },
                sweep_only: false,
            },
        ]
    }

    #[test]
    fn tls_and_island_patches_are_written_with_their_jumps() {
        let p = plan(patches());
        let host = HostIsa::default();
        let slot = TlsSlotRule::TEB_INLINE.slot(2).ok();
        let patching = Patching {
            plan: &p,
            tls_slot: slot,
            host: &host,
        };
        let mut image = image();
        let mut island = vec![0u8; PAGE_SIZE];
        let island_base = BASE + 0x1000;
        let applied = apply(
            &mut image,
            BASE,
            &mut island,
            island_base,
            &patching,
            &HatchTally::new(),
        )
        .unwrap();
        assert_eq!(applied.tls_sites, [TLS_RVA]);
        assert_eq!((applied.counts.tls, applied.counts.island), (1, 1));
        // gs:[0x1490]: the same length.
        assert_eq!(
            image[TLS_RVA as usize..][..9],
            [0x65, 0x48, 0x8b, 0x04, 0x25, 0x90, 0x14, 0x00, 0x00]
        );
        // jmp to the island, then int3 over the rest of the covered bytes.
        let site = &image[ISLAND_RVA as usize..][..CLZERO_MOV.len()];
        let jump = jmp_rel32(BASE + u64::from(ISLAND_RVA), island_base).unwrap();
        assert_eq!(site[..5], jump);
        assert_eq!(site[5..], [INT3; 3]);
        // The routine, the moved instruction, the jump back past them.
        assert_eq!(island[..6], [0x90, 0xb8, 0x01, 0x00, 0x00, 0x00]);
        let back = jmp_rel32(island_base + 6, BASE + u64::from(ISLAND_RVA) + 8).unwrap();
        assert_eq!(island[6..11], back);
    }

    #[test]
    fn a_trap_keeps_its_int3_and_gets_its_routine_with_a_jump_back() {
        // `clzero` alone at the island patch's site, as a trap.
        let clzero = &CLZERO_MOV[..3];
        let p = plan(vec![Patch {
            rva: ISLAND_RVA,
            expect: clzero.to_vec(),
            replace: vec![INT3, 0x01, 0xfc],
            kind: PatchKind::Trap,
            sweep_only: false,
        }]);
        let host = HostIsa::default();
        let patching = Patching {
            plan: &p,
            tls_slot: None,
            host: &host,
        };
        let mut image = image();
        let mut island = vec![0u8; PAGE_SIZE];
        let island_base = BASE + 0x1000;
        let applied = apply(
            &mut image,
            BASE,
            &mut island,
            island_base,
            &patching,
            &HatchTally::new(),
        )
        .unwrap();
        assert_eq!(applied.trap_sites, [ISLAND_RVA]);
        assert_eq!(image[ISLAND_RVA as usize..][..3], [INT3, 0x01, 0xfc]);
        let routine = anaconda_scan::routine::routine_for(clzero).unwrap();
        assert_eq!(island[..routine.len()], routine[..]);
        let back = jmp_rel32(
            island_base + routine.len() as u64,
            BASE + u64::from(ISLAND_RVA) + 3,
        )
        .unwrap();
        assert_eq!(island[routine.len()..][..JMP_REL32_SIZE], back);
    }

    #[test]
    fn each_sweep_only_patch_applied_is_counted_once() {
        let host = HostIsa::default();
        let tally_of = |sweep_only: bool| {
            let mut patches = patches();
            patches[0].sweep_only = sweep_only;
            let p = plan(patches);
            let patching = Patching {
                plan: &p,
                tls_slot: TlsSlotRule::TEB_INLINE.slot(0).ok(),
                host: &host,
            };
            let hatches = HatchTally::new();
            let mut island = vec![0u8; PAGE_SIZE];
            let applied = apply(
                &mut image(),
                BASE,
                &mut island,
                BASE + 0x1000,
                &patching,
                &hatches,
            )
            .unwrap();
            assert_eq!(applied.counts.sweep_only, usize::from(sweep_only));
            hatches.get(Hatch::SweepOnlyPatch)
        };
        assert_eq!(tally_of(true), 1);
        assert_eq!(tally_of(false), 0);
    }

    #[test]
    fn a_sweep_only_patch_not_applied_is_not_counted() {
        let mut patches = patches();
        patches[0].sweep_only = true;
        let p = plan(patches);
        let host = HostIsa::default();
        let patching = Patching {
            plan: &p,
            tls_slot: TlsSlotRule::TEB_INLINE.slot(0).ok(),
            host: &host,
        };
        let mut image = image();
        // The island patch after it does not match, so nothing is written.
        image[ISLAND_RVA as usize] = 0x90;
        let hatches = HatchTally::new();
        let mut island = vec![0u8; PAGE_SIZE];
        apply(
            &mut image,
            BASE,
            &mut island,
            BASE + 0x1000,
            &patching,
            &hatches,
        )
        .unwrap_err();
        assert_eq!(hatches.get(Hatch::SweepOnlyPatch), 0);
    }

    #[test]
    fn a_mismatched_expect_names_both_and_writes_nothing() {
        let p = plan(patches());
        let host = HostIsa::default();
        let patching = Patching {
            plan: &p,
            tls_slot: TlsSlotRule::TEB_INLINE.slot(0).ok(),
            host: &host,
        };
        let mut image = image();
        image[ISLAND_RVA as usize] = 0x90;
        let before = image.clone();
        let mut island = vec![0u8; PAGE_SIZE];
        let e = apply(
            &mut image,
            BASE,
            &mut island,
            BASE + 0x1000,
            &patching,
            &HatchTally::new(),
        )
        .unwrap_err();
        assert_eq!(
            e,
            PatchError::Expect {
                rva: ISLAND_RVA,
                expected: CLZERO_MOV.to_vec(),
                found: [&[0x90][..], &CLZERO_MOV[1..]].concat(),
            }
        );
        assert!(
            e.to_string()
                .contains("expected 0f01fcb801000000 but the image holds 9001fcb801000000"),
            "{e}"
        );
        // The TLS patch before it was not written either.
        assert_eq!(image, before);
    }

    #[test]
    fn a_patch_outside_the_image_or_without_a_slot_is_refused() {
        let mut p = plan(patches());
        p.patches[1].rva = 0xfc;
        let host = HostIsa::default();
        let mut island = vec![0u8; PAGE_SIZE];
        let patching = Patching {
            plan: &p,
            tls_slot: TlsSlotRule::TEB_INLINE.slot(0).ok(),
            host: &host,
        };
        let e = apply(
            &mut image(),
            BASE,
            &mut island,
            BASE + 0x1000,
            &patching,
            &HatchTally::new(),
        )
        .unwrap_err();
        assert_eq!(e, PatchError::OutsideImage { rva: 0xfc });

        let p = plan(patches());
        let patching = Patching {
            plan: &p,
            tls_slot: None,
            host: &host,
        };
        let e = apply(
            &mut image(),
            BASE,
            &mut island,
            BASE + 0x1000,
            &patching,
            &HatchTally::new(),
        )
        .unwrap_err();
        assert_eq!(e, PatchError::NoTlsSlot { sites: 1 });
    }

    #[test]
    fn an_island_out_of_reach_is_refused() {
        let p = plan(patches());
        let host = HostIsa::default();
        let patching = Patching {
            plan: &p,
            tls_slot: TlsSlotRule::TEB_INLINE.slot(0).ok(),
            host: &host,
        };
        let mut island = vec![0u8; PAGE_SIZE];
        let site = BASE + u64::from(ISLAND_RVA);
        let rel32_end = |at: u64| at + JMP_REL32_SIZE as u64;
        // The routine is 6 bytes and jumps back to site + 8. Above the
        // site, at the forward jump's farthest reach, the jump back does
        // not reach; below it, one byte past that reach, only the jump
        // back reaches.
        let above = rel32_end(site) + i32::MAX as u64;
        let below = rel32_end(site) - (1 << 31) - 1;
        assert!(jmp_rel32(site, above).is_some());
        assert!(jmp_rel32(below + 6, site + 8).is_some());
        for island_base in [above, below] {
            let before = image();
            let mut patched = image();
            let e = apply(
                &mut patched,
                BASE,
                &mut island,
                island_base,
                &patching,
                &HatchTally::new(),
            )
            .unwrap_err();
            assert_eq!(e, PatchError::OutOfReach { rva: ISLAND_RVA });
            assert_eq!(patched, before);
        }
    }

    #[test]
    fn an_island_too_small_for_the_routines_is_refused() {
        let p = plan(patches());
        let host = HostIsa::default();
        let patching = Patching {
            plan: &p,
            tls_slot: TlsSlotRule::TEB_INLINE.slot(0).ok(),
            host: &host,
        };
        let mut island = vec![0u8; 1];
        let e = apply(
            &mut image(),
            BASE,
            &mut island,
            BASE + 0x1000,
            &patching,
            &HatchTally::new(),
        )
        .unwrap_err();
        assert!(
            e.to_string()
                .contains("the island needs 0x10 bytes, more than its 0x1"),
            "{e}"
        );
    }

    /// [`patches`], moved into TestPe's .text.
    fn text_patches() -> Vec<Patch> {
        let mut patches = patches();
        for p in &mut patches {
            p.rva += TestPe::TEXT_RVA;
        }
        patches
    }

    #[test]
    fn check_refuses_a_plan_with_refusals_or_tls_sites_and_no_slot() {
        use anaconda_scan::plan::{Reason, Refusal, SiteClass};
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        let host = HostIsa::default();
        let mut p = plan(text_patches());
        p.exe_sha256 = exe_sha256(&exe);
        fn patching<'p>(
            plan: &'p PatchPlan,
            tls_slot: Option<TlsSlot>,
            host: &'p HostIsa,
        ) -> Patching<'p> {
            Patching {
                plan,
                tls_slot,
                host,
            }
        }
        assert_eq!(
            check(&exe, &patching(&p, None, &host)),
            Err(PatchError::NoTlsSlot { sites: 1 })
        );
        let slot = TlsSlotRule::TEB_INLINE.slot(1).ok();
        assert_eq!(check(&exe, &patching(&p, slot, &host)), Ok(()));
        p.refusals.push(Refusal {
            rva: TestPe::TEXT_RVA + TLS_RVA,
            len: 9,
            mnemonic: "mov".into(),
            class: SiteClass::Tls,
            reason: Reason::SweepOnly,
        });
        let e = check(&exe, &patching(&p, slot, &host)).unwrap_err();
        assert!(e.to_string().contains("cannot be applied"), "{e}");
    }

    #[test]
    fn check_refuses_a_patch_outside_the_code() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        let host = HostIsa::default();
        let text = exe.section_of(TestPe::TEXT_RVA).unwrap();
        let text_end = TestPe::TEXT_RVA + text.file_backed_size();
        let in_place = |rva: u32| Patch {
            rva,
            expect: vec![0x90; 4],
            replace: vec![0xcc; 4],
            kind: PatchKind::InPlace,
            sweep_only: false,
        };
        let check_at = |rva: u32| {
            let mut p = plan(vec![in_place(rva)]);
            p.exe_sha256 = exe_sha256(&exe);
            let patching = Patching {
                plan: &p,
                tls_slot: None,
                host: &host,
            };
            check(&exe, &patching)
        };
        assert_eq!(check_at(TestPe::TEXT_RVA), Ok(()));
        assert_eq!(check_at(text_end - 4), Ok(()));
        // The headers, a data section, and across the end of .text's file
        // data.
        for rva in [0x10, TestPe::DATA_RVA, text_end - 3] {
            assert_eq!(check_at(rva), Err(PatchError::NotCode { rva }), "{rva:#x}");
        }
        let e = check_at(TestPe::DATA_RVA).unwrap_err();
        assert!(
            e.to_string().contains("not inside one executable section"),
            "{e}"
        );
    }
}
