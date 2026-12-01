//! Applying a patch plan ([`anaconda_scan::plan`]) to the mapped image,
//! before any page protection is set.
//!
//! The plan is checked first: it must be for this executable (by SHA-256),
//! usable on this host (every feature it leaves native is present), and
//! carry no refusal; a plan that rewrites TLS sites needs the run's slot.
//! Then every patch's `expect` bytes are compared with the image (after
//! relocation, so at any base), and only when all of them match is
//! anything written: a mismatch names the RVA and both byte strings, and
//! leaves the image as it was.
//!
//! Island routines go in the patch island, which follows the stub
//! trampolines in the arena right after the image, so every `jmp rel32`
//! reaches (both are well inside ±2 GiB).

use anaconda_loader::Executable;
use anaconda_scan::encode::{jmp_rel32, JMP_REL32_SIZE};
use anaconda_scan::isa::HostIsa;
use anaconda_scan::plan::{exe_sha256, hex, Counts, PatchKind, PatchPlan, TlsSlot, INT3};
use std::fmt;

use crate::PAGE_SIZE;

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
    /// Patches by kind.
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
    let sites = plan.counts().tls;
    if sites > 0 && patching.tls_slot.is_none() {
        return Err(PatchError::NoTlsSlot { sites });
    }
    Ok(())
}

/// Bytes the island takes in the arena: whole pages.
pub fn island_size(plan: &PatchPlan) -> usize {
    plan.island_layout().1.next_multiple_of(PAGE_SIZE)
}

/// Applies `patching` (already [`check`]ed) to `image`, mapped at
/// `image_base`, laying its routines out in `island` at `island_base`.
/// Works out every write first, so a mismatched `expect` or a routine out
/// of reach leaves both untouched.
pub fn apply(
    image: &mut [u8],
    image_base: u64,
    island: &mut [u8],
    island_base: u64,
    patching: &Patching,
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
                let offset = offset.ok_or_else(|| {
                    PatchError::Plan(format!("no island room for the patch at {:#x}", p.rva))
                })?;
                let routine_va = island_base + offset as u64;
                let out_of_reach = PatchError::OutOfReach { rva: p.rva };
                let back = jmp_rel32(
                    routine_va + p.replace.len() as u64,
                    site_va + p.expect.len() as u64,
                )
                .ok_or_else(|| out_of_reach.clone())?;
                let jump = jmp_rel32(site_va, routine_va).ok_or(out_of_reach)?;
                island_writes.push((offset, [p.replace.as_slice(), &back].concat()));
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
    use anaconda_scan::plan::{Patch, TlsSlotRule, FORMAT};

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
            },
            Patch {
                rva: ISLAND_RVA,
                expect: CLZERO_MOV.to_vec(),
                // A stand-in routine (`nop`) and the moved `mov eax, 1`.
                replace: [&[0x90][..], &CLZERO_MOV[3..]].concat(),
                kind: PatchKind::Island { site_len: 3 },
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
        let applied = apply(&mut image, BASE, &mut island, island_base, &patching).unwrap();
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
        let e = apply(&mut image, BASE, &mut island, BASE + 0x1000, &patching).unwrap_err();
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
        let e = apply(&mut image(), BASE, &mut island, BASE + 0x1000, &patching).unwrap_err();
        assert_eq!(e, PatchError::OutsideImage { rva: 0xfc });

        let p = plan(patches());
        let patching = Patching {
            plan: &p,
            tls_slot: None,
            host: &host,
        };
        let e = apply(&mut image(), BASE, &mut island, BASE + 0x1000, &patching).unwrap_err();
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
        let far = BASE + (1 << 32);
        let e = apply(&mut image(), BASE, &mut island, far, &patching).unwrap_err();
        assert_eq!(e, PatchError::OutOfReach { rva: ISLAND_RVA });
    }

    #[test]
    fn check_refuses_a_plan_with_refusals_or_tls_sites_and_no_slot() {
        use anaconda_loader::testpe::TestPe;
        use anaconda_scan::plan::{Reason, Refusal, SiteClass};
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        let host = HostIsa::default();
        let mut p = plan(patches());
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
            rva: TLS_RVA,
            len: 9,
            mnemonic: "mov".into(),
            class: SiteClass::Tls,
            reason: Reason::SweepOnly,
        });
        let e = check(&exe, &patching(&p, slot, &host)).unwrap_err();
        assert!(e.to_string().contains("cannot be applied"), "{e}");
    }

    #[test]
    fn island_size_is_whole_pages() {
        assert_eq!(island_size(&plan(Vec::new())), 0);
        assert_eq!(island_size(&plan(patches())), PAGE_SIZE);
    }
}
