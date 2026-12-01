//! Instruction-set extensions: which cpuid features count as the baseline
//! every supported host has, and the host's own feature set to compare the
//! rest against.
//!
//! The console's CPU is a Zen 2. The baseline is the host floor the
//! project supports, x86-64-v3 (current Intel and AMD desktop parts, back
//! to Haswell and Excavator), plus hints that run as no-ops where absent
//! and the features of instructions the scan reports in their own right
//! (`syscall`, `rdtsc` ...; see [`crate::site::SpecialKind`]). Any other
//! feature iced reports is a site, and the census says whether the host
//! has it: ADX, AES, PCLMULQDQ, RDRAND, RDSEED, XSAVEOPT, XSAVEC and
//! CLFLUSHOPT (Zen 2 has them, a v3 host may not), SSE4a (`insertq`,
//! `extrq`), CLZERO, MONITORX/MWAITX, RDPID, SHA, CLWB, AVX-512, TBM, XOP,
//! FMA4 and anything not listed here.

use iced_x86::{Code, CpuidFeature};

/// Whether `feature` is in the baseline: assumed present on every host
/// and never a site. Only x86-64-v3 (with the x86-64 base it builds on)
/// and the exceptions noted below.
pub fn is_baseline(feature: CpuidFeature) -> bool {
    use CpuidFeature as F;
    matches!(
        feature,
        F::INTEL8086
            | F::INTEL186
            | F::INTEL286
            | F::INTEL386
            | F::INTEL486
            | F::X64
            | F::CPUID
            | F::CMOV
            | F::CX8
            | F::CMPXCHG16B
            | F::FPU
            | F::FPU287
            | F::FPU387
            | F::MMX
            | F::SSE
            | F::SSE2
            | F::SSE3
            | F::SSSE3
            | F::SSE4_1
            | F::SSE4_2
            | F::AVX
            | F::AVX2
            | F::FMA
            | F::F16C
            | F::BMI1
            | F::BMI2
            | F::LZCNT
            | F::POPCNT
            | F::MOVBE
            | F::FXSR
            | F::XSAVE
            | F::CLFSH
            | F::PAUSE
            | F::MULTIBYTENOP
            // A hint: parts that do not report it run it as a no-op.
            | F::PREFETCHW
            // Reported as special instructions instead.
            | F::TSC
            | F::RDTSCP
            | F::SYSCALL
            | F::SEP
            | F::MSR
    )
}

/// The features `code` needs beyond the baseline.
pub fn extensions(code: Code) -> impl Iterator<Item = CpuidFeature> {
    code.cpuid_features()
        .iter()
        .copied()
        .filter(|&f| !is_baseline(f))
}

/// Bits in [`HostIsa`]: iced numbers its cpuid features below this.
const FEATURE_BITS: usize = 256;
const WORD_BITS: usize = u64::BITS as usize;

/// A set of cpuid features a host has. Passed in, never global: the real
/// host's comes from [`HostIsa::detect`], tests build a fixed one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostIsa {
    words: [u64; FEATURE_BITS / WORD_BITS],
}

impl HostIsa {
    /// A host with exactly `features` beyond the baseline.
    pub fn with(features: &[CpuidFeature]) -> HostIsa {
        let mut host = HostIsa::default();
        for &f in features {
            let i = f as usize;
            host.words[i / WORD_BITS] |= 1 << (i % WORD_BITS);
        }
        host
    }

    /// Whether the host has `feature`. Baseline features always count as
    /// present.
    pub fn has(&self, feature: CpuidFeature) -> bool {
        let i = feature as usize;
        is_baseline(feature) || self.words[i / WORD_BITS] & (1 << (i % WORD_BITS)) != 0
    }

    /// Whether the host runs `code` natively.
    pub fn runs(&self, code: Code) -> bool {
        extensions(code).all(|f| self.has(f))
    }

    /// The features of this machine's CPU, from `cpuid` and, for AVX and
    /// AVX-512 state, the OS's support as the standard library reports it.
    /// A feature this table does not know counts as missing, so the census
    /// reports it rather than assuming it.
    #[cfg(target_arch = "x86_64")]
    pub fn detect() -> HostIsa {
        detect::detect()
    }

    /// Not an x86-64 machine: no feature beyond the baseline.
    #[cfg(not(target_arch = "x86_64"))]
    pub fn detect() -> HostIsa {
        HostIsa::default()
    }
}

#[cfg(target_arch = "x86_64")]
mod detect {
    use super::HostIsa;
    use iced_x86::CpuidFeature as F;
    use std::arch::x86_64::{__cpuid_count, CpuidResult};

    /// Leaf 0 and 0x8000_0000 give the highest standard and extended leaf.
    const STANDARD_MAX: u32 = 0;
    const EXTENDED_MAX: u32 = 0x8000_0000;
    const FEATURES: u32 = 1;
    const STRUCTURED: u32 = 7;
    /// Leaf 0xD subleaf 1: the XSAVE variants.
    const XSAVE_FEATURES: u32 = 0xd;
    const EXTENDED_FEATURES: u32 = 0x8000_0001;
    const EXTENDED_IDS: u32 = 0x8000_0008;

    #[derive(Clone, Copy)]
    enum Reg {
        Eax,
        Ebx,
        Ecx,
        Edx,
    }

    /// OS state a feature's registers need saved on a context switch.
    #[derive(Clone, Copy)]
    enum Os {
        None,
        Avx,
        Avx512,
    }

    /// (feature, leaf, subleaf, register, bit, OS state), from the vendors'
    /// cpuid documentation.
    const BITS: &[(F, u32, u32, Reg, u32, Os)] = &[
        (F::PCLMULQDQ, FEATURES, 0, Reg::Ecx, 1, Os::None),
        (F::MONITOR, FEATURES, 0, Reg::Ecx, 3, Os::None),
        (F::AES, FEATURES, 0, Reg::Ecx, 25, Os::None),
        (F::RDRAND, FEATURES, 0, Reg::Ecx, 30, Os::None),
        (F::FSGSBASE, STRUCTURED, 0, Reg::Ebx, 0, Os::None),
        (F::HLE, STRUCTURED, 0, Reg::Ebx, 4, Os::None),
        (F::INVPCID, STRUCTURED, 0, Reg::Ebx, 10, Os::None),
        (F::RTM, STRUCTURED, 0, Reg::Ebx, 11, Os::None),
        (F::AVX512F, STRUCTURED, 0, Reg::Ebx, 16, Os::Avx512),
        (F::AVX512DQ, STRUCTURED, 0, Reg::Ebx, 17, Os::Avx512),
        (F::RDSEED, STRUCTURED, 0, Reg::Ebx, 18, Os::None),
        (F::ADX, STRUCTURED, 0, Reg::Ebx, 19, Os::None),
        (F::AVX512_IFMA, STRUCTURED, 0, Reg::Ebx, 21, Os::Avx512),
        (F::CLFLUSHOPT, STRUCTURED, 0, Reg::Ebx, 23, Os::None),
        (F::CLWB, STRUCTURED, 0, Reg::Ebx, 24, Os::None),
        (F::AVX512PF, STRUCTURED, 0, Reg::Ebx, 26, Os::Avx512),
        (F::AVX512ER, STRUCTURED, 0, Reg::Ebx, 27, Os::Avx512),
        (F::AVX512CD, STRUCTURED, 0, Reg::Ebx, 28, Os::Avx512),
        (F::SHA, STRUCTURED, 0, Reg::Ebx, 29, Os::None),
        (F::AVX512BW, STRUCTURED, 0, Reg::Ebx, 30, Os::Avx512),
        (F::AVX512VL, STRUCTURED, 0, Reg::Ebx, 31, Os::Avx512),
        (F::AVX512_VBMI, STRUCTURED, 0, Reg::Ecx, 1, Os::Avx512),
        (F::PKU, STRUCTURED, 0, Reg::Ecx, 3, Os::None),
        (F::WAITPKG, STRUCTURED, 0, Reg::Ecx, 5, Os::None),
        (F::AVX512_VBMI2, STRUCTURED, 0, Reg::Ecx, 6, Os::Avx512),
        (F::GFNI, STRUCTURED, 0, Reg::Ecx, 8, Os::None),
        (F::VAES, STRUCTURED, 0, Reg::Ecx, 9, Os::Avx),
        (F::VPCLMULQDQ, STRUCTURED, 0, Reg::Ecx, 10, Os::Avx),
        (F::AVX512_VNNI, STRUCTURED, 0, Reg::Ecx, 11, Os::Avx512),
        (F::AVX512_BITALG, STRUCTURED, 0, Reg::Ecx, 12, Os::Avx512),
        (F::AVX512_VPOPCNTDQ, STRUCTURED, 0, Reg::Ecx, 14, Os::Avx512),
        (F::RDPID, STRUCTURED, 0, Reg::Ecx, 22, Os::None),
        (F::CLDEMOTE, STRUCTURED, 0, Reg::Ecx, 25, Os::None),
        (F::MOVDIRI, STRUCTURED, 0, Reg::Ecx, 27, Os::None),
        (F::MOVDIR64B, STRUCTURED, 0, Reg::Ecx, 28, Os::None),
        (F::AVX512_4VNNIW, STRUCTURED, 0, Reg::Edx, 2, Os::Avx512),
        (F::AVX512_4FMAPS, STRUCTURED, 0, Reg::Edx, 3, Os::Avx512),
        (
            F::AVX512_VP2INTERSECT,
            STRUCTURED,
            0,
            Reg::Edx,
            8,
            Os::Avx512,
        ),
        (F::SERIALIZE, STRUCTURED, 0, Reg::Edx, 14, Os::None),
        (F::AVX512_FP16, STRUCTURED, 0, Reg::Edx, 23, Os::Avx512),
        (F::AVX_VNNI, STRUCTURED, 1, Reg::Eax, 4, Os::Avx),
        (F::XSAVEOPT, XSAVE_FEATURES, 1, Reg::Eax, 0, Os::None),
        (F::XSAVEC, XSAVE_FEATURES, 1, Reg::Eax, 1, Os::None),
        (F::AVX512_BF16, STRUCTURED, 1, Reg::Eax, 5, Os::Avx512),
        (F::SSE4A, EXTENDED_FEATURES, 0, Reg::Ecx, 6, Os::None),
        (F::XOP, EXTENDED_FEATURES, 0, Reg::Ecx, 11, Os::Avx),
        (F::FMA4, EXTENDED_FEATURES, 0, Reg::Ecx, 16, Os::Avx),
        (F::TBM, EXTENDED_FEATURES, 0, Reg::Ecx, 21, Os::None),
        (F::MONITORX, EXTENDED_FEATURES, 0, Reg::Ecx, 29, Os::None),
        (F::CLZERO, EXTENDED_IDS, 0, Reg::Ebx, 0, Os::None),
        (F::RDPRU, EXTENDED_IDS, 0, Reg::Ebx, 4, Os::None),
    ];

    // `__cpuid_count` is an unsafe fn on older compilers (the workspace's
    // rust-version) and safe on newer ones; cpuid exists on every x86-64.
    #[allow(unused_unsafe)]
    fn cpuid(leaf: u32, subleaf: u32) -> CpuidResult {
        unsafe { __cpuid_count(leaf, subleaf) }
    }

    pub(super) fn detect() -> HostIsa {
        let standard_max = cpuid(STANDARD_MAX, 0).eax;
        let extended_max = cpuid(EXTENDED_MAX, 0).eax;
        let os_avx = std::arch::is_x86_feature_detected!("avx");
        let os_avx512 = std::arch::is_x86_feature_detected!("avx512f");
        let present: Vec<F> = BITS
            .iter()
            .filter(|&&(_, leaf, subleaf, reg, bit, os)| {
                let max = if leaf >= EXTENDED_MAX {
                    extended_max
                } else {
                    standard_max
                };
                if leaf > max {
                    return false;
                }
                let r = cpuid(leaf, subleaf);
                let value = match reg {
                    Reg::Eax => r.eax,
                    Reg::Ebx => r.ebx,
                    Reg::Ecx => r.ecx,
                    Reg::Edx => r.edx,
                };
                let os_ok = match os {
                    Os::None => true,
                    Os::Avx => os_avx,
                    Os::Avx512 => os_avx512,
                };
                value & (1 << bit) != 0 && os_ok
            })
            .map(|&(f, ..)| f)
            .collect();
        HostIsa::with(&present)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_feature_fits_the_set() {
        assert!(CpuidFeature::values().all(|f| (f as usize) < FEATURE_BITS));
    }

    #[test]
    fn baseline_is_always_present_and_extensions_follow_the_set() {
        let none = HostIsa::default();
        assert!(none.has(CpuidFeature::AVX2));
        assert!(!none.has(CpuidFeature::SSE4A));
        let amd = HostIsa::with(&[CpuidFeature::SSE4A, CpuidFeature::CLZERO]);
        assert!(amd.has(CpuidFeature::SSE4A) && amd.has(CpuidFeature::CLZERO));
        assert!(!amd.has(CpuidFeature::AVX512F));
        assert!(amd.runs(Code::Insertq_xmm_xmm_imm8_imm8));
        assert!(!none.runs(Code::Insertq_xmm_xmm_imm8_imm8));
        // Baseline-only instructions run everywhere.
        assert!(none.runs(Code::Mov_r64_rm64));
    }

    #[test]
    fn features_past_x86_64_v3_are_not_baseline() {
        use CpuidFeature as F;
        // Zen 2 has these; a v3 host (Haswell) lacks some of them.
        for f in [
            F::ADX,
            F::AES,
            F::PCLMULQDQ,
            F::RDRAND,
            F::RDSEED,
            F::XSAVEOPT,
            F::XSAVEC,
            F::CLFLUSHOPT,
        ] {
            assert!(!is_baseline(f), "{f:?}");
            assert!(!HostIsa::default().has(f), "{f:?}");
            assert!(HostIsa::with(&[f]).has(f), "{f:?}");
        }
        assert_eq!(
            extensions(Code::Adcx_r64_rm64).collect::<Vec<_>>(),
            [F::ADX]
        );
    }

    #[test]
    fn extensions_leave_out_the_baseline() {
        let ext: Vec<_> = extensions(Code::EVEX_Vaddps_zmm_k1z_zmm_zmmm512b32_er).collect();
        assert_eq!(ext, [CpuidFeature::AVX512F]);
        assert_eq!(extensions(Code::VEX_Vaddps_ymm_ymm_ymmm256).count(), 0);
        assert_eq!(extensions(Code::Syscall).count(), 0, "reported as special");
    }
}
