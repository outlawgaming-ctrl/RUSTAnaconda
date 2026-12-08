//! Which compiler a host entry goes to, and where DXC is found
//! (docs/shader-draw-form.md §12.4 steps 30 and 31): decided without a
//! GPU, so tested on every platform. FXC compiles every entry below
//! [`DXC_LEAST_BYTES`] of HLSL whose shape tables FXC takes
//! (`anaconda_shader::FXC_SHAPE_ENTRIES`); DXC, loaded at run time from
//! the user's machine (`gpu::dxc`), the others: FXC does not finish the
//! larger ones and refuses tables past its immediate constant buffer.

use std::path::{Path, PathBuf};

/// The default of `ANACONDA_DXC_LEAST_BYTES`: an entry of at least this
/// many bytes of HLSL is compiled by DXC. Every entry measured to compile
/// with FXC is about 30 times smaller; the one that did not finish is
/// 3 times larger.
pub const DXC_LEAST_BYTES: usize = 1 << 20;

/// The switch that picks DXC's optimization level.
pub const DXC_OPTIMIZE_SWITCH: &str = "ANACONDA_DXC_OPTIMIZE";

/// DXC's optimization flags, by level: `-O0` is the default, the others
/// are there to test whether the driver builds pipelines from optimized
/// DXIL that it refuses unoptimized (`E_OUTOFMEMORY` seen on large
/// compute entries at `-O0`).
const DXC_OPTIMIZATION_FLAGS: [&str; 4] = ["-O0", "-O1", "-O2", "-O3"];

/// DXC's optimization flag for `level` (`ANACONDA_DXC_OPTIMIZE`); levels
/// past the highest take the highest.
pub fn dxc_optimization_flag(level: u64) -> &'static str {
    let last = DXC_OPTIMIZATION_FLAGS.len() - 1;
    DXC_OPTIMIZATION_FLAGS[usize::try_from(level).map_or(last, |l| l.min(last))]
}

/// The switch that names DXC's folder.
pub const DXC_DIR_SWITCH: &str = "ANACONDA_DXC_DIR";

/// The compiler DXC loads by full path.
pub const DXCOMPILER: &str = "dxcompiler.dll";

/// The validator that signs DXC's containers, loaded from the same folder
/// before the compiler.
pub const DXIL: &str = "dxil.dll";

/// The Windows SDK's tools folder under the 32-bit program files folder;
/// each SDK version has a folder in it.
pub const KITS_BIN: [&str; 3] = ["Windows Kits", "10", "bin"];

/// The 64-bit tools' folder in an SDK version's folder.
pub const KITS_ARCH: &str = "x64";

/// The magic of a shader container, FXC's and DXC's alike.
const CONTAINER_MAGIC: &[u8; 4] = b"DXBC";

/// Where a container's digest lies: all zero in an unsigned one.
const DIGEST: std::ops::Range<usize> = 4..20;

/// The numbers in an SDK version's folder name (`10.0.22621.0`).
const VERSION_PARTS: usize = 4;

/// Whether an entry of `length` bytes of HLSL is compiled by DXC under
/// the threshold `least` (`ANACONDA_DXC_LEAST_BYTES`): from the threshold
/// up, and when FXC does not take its shape tables (`fxc_tables`, at most
/// `anaconda_shader::FXC_SHAPE_ENTRIES` entries); 0 sends none there.
pub fn uses_dxc(length: usize, fxc_tables: bool, least: usize) -> bool {
    least != 0 && (length >= least || !fxc_tables)
}

/// The length a queued entry of `length` bytes is ranked by: one that
/// DXC compiles ranks as the shortest. DXC takes such an entry in seconds,
/// where the shortest-first order would hold it behind every smaller FXC
/// entry, so a large compute program never compiled within a run.
pub fn queue_length(length: usize, goes_to_dxc: bool) -> usize {
    if goes_to_dxc {
        0
    } else {
        length
    }
}

/// The shader model 6.0 profile DXC compiles an FXC `profile`'s entry
/// for, or none for a profile with no such mapping (left to FXC).
pub fn dxc_profile(profile: &str) -> Option<&'static str> {
    match profile {
        "cs_5_0" => Some("cs_6_0"),
        "vs_5_0" => Some("vs_6_0"),
        "ps_5_0" => Some("ps_6_0"),
        "gs_5_0" => Some("gs_6_0"),
        _ => None,
    }
}

/// The four numbers of an SDK version folder's name, or none for a name
/// that is not one.
fn version(name: &str) -> Option<[u32; VERSION_PARTS]> {
    let mut parts = name.split('.');
    let mut numbers = [0; VERSION_PARTS];
    for number in &mut numbers {
        *number = parts.next()?.parse().ok()?;
    }
    parts.next().is_none().then_some(numbers)
}

/// The SDK version folder names in `names`, newest first by number (so
/// `10.0.9.0` is older than `10.0.10240.0`); other names are dropped.
pub fn newest_first(names: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut versions: Vec<_> = names
        .into_iter()
        .filter_map(|name| Some((version(&name)?, name)))
        .collect();
    versions.sort_by_key(|(numbers, _)| std::cmp::Reverse(*numbers));
    versions.into_iter().map(|(_, name)| name).collect()
}

/// The SDK's tools folder under the 32-bit program files folder.
pub fn kits_bin(program_files_x86: &Path) -> PathBuf {
    KITS_BIN
        .iter()
        .fold(program_files_x86.to_path_buf(), |path, part| {
            path.join(part)
        })
}

/// The folders to look for DXC in, first first: only `switch_dir` when
/// the switch names one (what was asked for is what runs), else the
/// host's own folder `exe_dir`, then each SDK version's 64-bit tools
/// under `kits_bin`, `versions` in the order given. A relative
/// `switch_dir` is an error: a search path could put another file there.
pub fn folders(
    switch_dir: Option<&Path>,
    exe_dir: Option<&Path>,
    kits_bin: Option<&Path>,
    versions: &[String],
) -> Result<Vec<PathBuf>, String> {
    if let Some(dir) = switch_dir {
        if !dir.is_absolute() {
            return Err(format!(
                "{DXC_DIR_SWITCH}={} is not an absolute folder",
                dir.display()
            ));
        }
        return Ok(vec![dir.to_path_buf()]);
    }
    let kits = kits_bin.into_iter().flat_map(|bin| {
        versions
            .iter()
            .map(move |version| bin.join(version).join(KITS_ARCH))
    });
    Ok(exe_dir
        .map(Path::to_path_buf)
        .into_iter()
        .chain(kits)
        .collect())
}

/// Whether the shader `container` is signed: its digest is not all zero.
/// A device refuses an unsigned DXIL container. An error for bytes that
/// are not a container.
pub fn is_signed(container: &[u8]) -> Result<bool, String> {
    if container.len() < DIGEST.end || !container.starts_with(CONTAINER_MAGIC) {
        return Err(format!(
            "not a shader container ({} bytes, starting {:02x?})",
            container.len(),
            &container[..container.len().min(CONTAINER_MAGIC.len())]
        ));
    }
    Ok(container[DIGEST].iter().any(|&byte| byte != 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_switch::{Default, REGISTRY};

    #[test]
    fn dxc_takes_entries_from_the_threshold_up_and_none_at_0() {
        assert!(!uses_dxc(DXC_LEAST_BYTES - 1, true, DXC_LEAST_BYTES));
        assert!(uses_dxc(DXC_LEAST_BYTES, true, DXC_LEAST_BYTES));
        assert!(uses_dxc(DXC_LEAST_BYTES + 1, true, DXC_LEAST_BYTES));
        assert!(!uses_dxc(0, true, 0), "0 sends no entry to DXC");
        assert!(!uses_dxc(usize::MAX, true, 0), "0 sends no entry to DXC");
        assert!(uses_dxc(1, true, 1), "1 sends every entry to DXC");
    }

    #[test]
    fn dxc_takes_a_small_entry_whose_shape_tables_fxc_does_not() {
        assert!(uses_dxc(1, false, DXC_LEAST_BYTES));
        assert!(!uses_dxc(1, false, 0), "0 sends no entry to DXC");
    }

    #[test]
    fn an_entry_dxc_compiles_ranks_first_in_the_queue() {
        assert_eq!(queue_length(DXC_LEAST_BYTES, true), 0);
        assert_eq!(queue_length(DXC_LEAST_BYTES, false), DXC_LEAST_BYTES);
    }

    #[test]
    fn the_switch_default_is_the_threshold() {
        let switch = REGISTRY
            .iter()
            .find(|s| s.name == "ANACONDA_DXC_LEAST_BYTES")
            .unwrap();
        assert_eq!(switch.default, Default::Count(DXC_LEAST_BYTES as u64));
    }

    #[test]
    fn each_stage_maps_to_its_6_0_profile() {
        assert_eq!(dxc_profile("cs_5_0"), Some("cs_6_0"));
        assert_eq!(dxc_profile("vs_5_0"), Some("vs_6_0"));
        assert_eq!(dxc_profile("ps_5_0"), Some("ps_6_0"));
        assert_eq!(dxc_profile("gs_5_0"), Some("gs_6_0"));
        assert_eq!(dxc_profile("hs_5_0"), None);
        assert_eq!(dxc_profile(""), None);
    }

    #[test]
    fn sdk_versions_are_ordered_by_number_newest_first() {
        let names = [
            "10.0.9.0",
            "10.0.10240.0",
            "arm64",
            "10.0.22621.0",
            "x64",
            "10.0.1",
            "10.0.1.0.0",
            "10.0.x.0",
        ];
        assert_eq!(
            newest_first(names.map(String::from)),
            ["10.0.22621.0", "10.0.10240.0", "10.0.9.0"]
        );
        assert!(newest_first(Vec::new()).is_empty());
    }

    #[test]
    fn the_switch_folder_is_the_only_one_tried() {
        let versions = ["10.0.2.0".to_string(), "10.0.1.0".to_string()];
        // Absolute on every host: "/sdk/dxc" has no drive on Windows.
        let switch = std::env::temp_dir().join("dxc");
        let (exe, bin) = (Path::new("/host"), Path::new("/kits/bin"));
        assert_eq!(
            folders(Some(&switch), Some(exe), Some(bin), &versions),
            Ok(vec![switch.clone()])
        );
        let e = folders(Some(Path::new("dxc")), Some(exe), Some(bin), &versions).unwrap_err();
        assert!(e.contains(DXC_DIR_SWITCH) && e.contains("absolute"), "{e}");
    }

    #[test]
    fn unset_the_host_folder_comes_before_each_sdk_newest_first() {
        let versions = ["10.0.2.0".to_string(), "10.0.1.0".to_string()];
        let (exe, bin) = (Path::new("/host"), Path::new("/kits/bin"));
        assert_eq!(
            folders(None, Some(exe), Some(bin), &versions),
            Ok(vec![
                exe.to_path_buf(),
                bin.join("10.0.2.0").join(KITS_ARCH),
                bin.join("10.0.1.0").join(KITS_ARCH),
            ])
        );
        assert_eq!(
            folders(None, None, Some(bin), &versions[..1]),
            Ok(vec![bin.join("10.0.2.0").join(KITS_ARCH)])
        );
        assert_eq!(folders(None, None, None, &versions), Ok(vec![]));
    }

    #[test]
    fn the_kits_folder_is_under_program_files() {
        assert_eq!(
            kits_bin(Path::new("/pf")),
            Path::new("/pf/Windows Kits/10/bin")
        );
    }

    #[test]
    fn a_container_is_signed_when_its_digest_is_not_all_zero() {
        let mut container = [0u8; 32];
        container[..4].copy_from_slice(CONTAINER_MAGIC);
        assert_eq!(is_signed(&container), Ok(false));
        container[DIGEST.end - 1] = 1;
        assert_eq!(is_signed(&container), Ok(true));
        container[DIGEST.end - 1] = 0;
        container[DIGEST.end] = 1;
        assert_eq!(is_signed(&container), Ok(false), "past the digest");
        assert!(is_signed(&container[..DIGEST.end - 1]).is_err(), "short");
        container[0] = b'X';
        assert!(is_signed(&container).is_err(), "wrong magic");
        assert!(is_signed(&[]).is_err());
    }
    #[test]
    fn optimization_flag_by_level() {
        assert_eq!(dxc_optimization_flag(0), "-O0");
        assert_eq!(dxc_optimization_flag(3), "-O3");
        assert_eq!(dxc_optimization_flag(9), "-O3");
        let switch = REGISTRY
            .iter()
            .find(|s| s.name == DXC_OPTIMIZE_SWITCH)
            .expect("registered");
        assert_eq!(switch.default, Default::Count(0));
    }
}
