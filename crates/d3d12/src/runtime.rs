//! Which D3D12 runtime the host's devices run on (docs/design.md §2.1,
//! §2.5; docs/shader-draw-form.md §12.4 step 67.0a): Microsoft's D3D12
//! Agility SDK when its files are found, else the OS's own D3D12. GPU
//! upload heaps need a runtime newer than most OSes carry.
//!
//! The SDK is taken through `ID3D12SDKConfiguration1::CreateDeviceFactory`
//! and `ID3D12DeviceFactory::ApplyToGlobalState`, once, before anything
//! else touches D3D12: no exports from the exe, no Developer Mode, and
//! every device is still made by `D3D12CreateDevice`, so a process keeps
//! one device per adapter. The files are fetched by
//! `tools/agility-sdk/fetch.py`, never shipped in git. Where they are
//! looked for and what the run says are decided here without a GPU, so
//! tested on every platform; the Windows half only applies the choice.

use anaconda_measure::{Hatch, HatchTally};
use anaconda_switch::Switches;
use std::ffi::{CStr, CString};
use std::fmt;
use std::path::{Path, PathBuf};

/// The pinned SDK's `D3D12SDKVersion`. `windows-rs` has a
/// `D3D12_SDK_VERSION` of its own headers' release: not this one.
pub const SDK_VERSION: u32 = 620;

/// The pinned SDK's release, as `tools/agility-sdk/fetch.py` fetches it.
pub const SDK_RELEASE: &str = "1.620.2";

/// The switch that turns the SDK off, to compare against the OS's runtime.
pub const SWITCH: &str = "ANACONDA_AGILITY_SDK";

/// The switch that names the SDK's folder.
pub const DIR_SWITCH: &str = "ANACONDA_AGILITY_SDK_DIR";

/// The local work folder's switch.
const WORK_SWITCH: &str = "ANACONDA_WORK";

/// The runtime the SDK's folder must hold.
pub const CORE: &str = "D3D12Core.dll";

/// The SDK's folder next to the host's exe.
pub const EXE_SUBFOLDER: &str = "D3D12";

/// The SDK's folder in the work folder, where the fetch script writes.
pub const WORK_SUBFOLDER: &str = "agility-sdk";

/// What fetches the files, for the line that says they are missing.
pub const FETCH_SCRIPT: &str = "tools/agility-sdk/fetch.py";

/// The separator the SDK path ends with: D3D12 takes a folder path with a
/// trailing one.
const SEPARATOR: char = '\\';

/// Which runtime the process's devices run on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selection {
    /// The Agility SDK from `folder`, applied to the process.
    Agility { folder: PathBuf },
    /// The OS's own, as `ANACONDA_AGILITY_SDK=0` asks.
    Off,
    /// The OS's own, though the SDK was wanted: `why` it was not used.
    Inbox { why: String },
}

impl Selection {
    /// Counts [`Hatch::InboxRuntime`] in `hatches` when the SDK was wanted
    /// and not used.
    pub fn count(&self, hatches: &HatchTally) {
        if matches!(self, Selection::Inbox { .. }) {
            hatches.add(Hatch::InboxRuntime);
        }
    }
}

impl fmt::Display for Selection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[graphics] D3D12 runtime: ")?;
        match self {
            Selection::Agility { folder } => write!(
                f,
                "Agility SDK {SDK_RELEASE} (version {SDK_VERSION}) from {}",
                folder.display()
            ),
            Selection::Off => write!(f, "the OS's own ({SWITCH}=0)"),
            Selection::Inbox { why } => {
                write!(f, "the OS's own; Agility SDK {SDK_RELEASE} not used: {why}")
            }
        }
    }
}

/// The folders to look for the SDK in, first first: only `switch_dir`
/// when the switch names one (what was asked for is what runs), else
/// [`EXE_SUBFOLDER`] in the host's folder `exe_dir`, then
/// [`WORK_SUBFOLDER`] in the work folder `work_dir`. A relative
/// `switch_dir` is an error: a search path could put another file there.
pub fn folders(
    switch_dir: Option<&Path>,
    exe_dir: Option<&Path>,
    work_dir: Option<&Path>,
) -> Result<Vec<PathBuf>, String> {
    if let Some(dir) = switch_dir {
        if !dir.is_absolute() {
            return Err(format!(
                "{DIR_SWITCH}={} is not an absolute folder",
                dir.display()
            ));
        }
        return Ok(vec![dir.to_path_buf()]);
    }
    Ok(exe_dir
        .map(|dir| dir.join(EXE_SUBFOLDER))
        .into_iter()
        .chain(work_dir.map(|dir| dir.join(WORK_SUBFOLDER)))
        .collect())
}

/// The SDK path D3D12 takes for `folder`: absolute, with one trailing
/// separator, as a C string. The runtime reads it as an ANSI string, so a
/// folder that is not ASCII is refused rather than passed in a form it
/// may misread.
pub fn sdk_path(folder: &Path) -> Result<CString, String> {
    if !folder.is_absolute() {
        return Err(format!("{} is not an absolute folder", folder.display()));
    }
    let text = folder
        .to_str()
        .filter(|text| text.is_ascii())
        .ok_or_else(|| format!("{} is not an ASCII path", folder.display()))?;
    let mut path = text.trim_end_matches(['\\', '/']).to_string();
    path.push(SEPARATOR);
    CString::new(path).map_err(|_| format!("{} holds a NUL", folder.display()))
}

/// The runtime `switches` choose, with the host's folder `exe_dir`:
/// [`Selection::Off`] when the switch says 0, else the first folder of
/// [`folders`] holding [`CORE`], applied by `apply` (given its
/// [`sdk_path`]). Every failure on the way is a [`Selection::Inbox`]
/// saying why; nothing reaches D3D12 before `apply`.
pub fn choose(
    switches: &Switches,
    exe_dir: Option<&Path>,
    apply: impl FnOnce(&CStr) -> Result<(), String>,
) -> Selection {
    if !switches.flag(SWITCH) {
        return Selection::Off;
    }
    let applied = find(switches, exe_dir).and_then(|folder| {
        apply(&sdk_path(&folder)?)?;
        Ok(folder)
    });
    match applied {
        Ok(folder) => Selection::Agility { folder },
        Err(why) => Selection::Inbox { why },
    }
}

/// The first folder [`folders`] gives that holds [`CORE`].
fn find(switches: &Switches, exe_dir: Option<&Path>) -> Result<PathBuf, String> {
    let switch_dir = switches.text(DIR_SWITCH).map(PathBuf::from);
    let work_dir = switches.text(WORK_SWITCH).map(PathBuf::from);
    let candidates = folders(switch_dir.as_deref(), exe_dir, work_dir.as_deref())?;
    if let Some(folder) = candidates.iter().find(|dir| dir.join(CORE).is_file()) {
        return Ok(folder.clone());
    }
    let looked: Vec<String> = candidates
        .iter()
        .map(|dir| dir.display().to_string())
        .collect();
    Err(format!(
        "no {CORE} in {}: run {FETCH_SCRIPT}",
        if looked.is_empty() {
            format!("any folder (set {DIR_SWITCH} or {WORK_SWITCH})")
        } else {
            looked.join(", ")
        }
    ))
}

/// The runtime chosen for the process, chosen and applied at the first
/// call, which prints its line once. D3D12's SDK choice is the process's,
/// as a loaded DXC is (`gpu::dxc::loaded`), and must come before anything
/// else touches D3D12: every entry that reaches D3D12 before a device
/// calls this first.
#[cfg(windows)]
pub fn selected() -> &'static Selection {
    static SELECTED: std::sync::OnceLock<Selection> = std::sync::OnceLock::new();
    SELECTED.get_or_init(|| {
        let selection = match Switches::from_env() {
            Ok(switches) => {
                let exe_dir = std::env::current_exe()
                    .ok()
                    .and_then(|exe| exe.parent().map(Path::to_path_buf));
                choose(&switches, exe_dir.as_deref(), apply)
            }
            Err(e) => Selection::Inbox { why: e.to_string() },
        };
        eprintln!("{selection}");
        selection
    })
}

/// Calls the C runtime's `rand_s` once, so it finds its system random
/// source before the SDK loads. Once the SDK's runtime was loaded, a first
/// `rand_s` (XInput's input host seeding a hash) could no longer find that
/// source (error 127) and the C runtime ended the process in a fast fail;
/// found once, it is kept for the process.
#[cfg(windows)]
fn prime_crt_random() {
    extern "C" {
        fn rand_s(value: *mut u32) -> i32;
    }
    let mut value = 0u32;
    // SAFETY: an out pointer to a local.
    let error = unsafe { rand_s(&mut value) };
    if error != 0 {
        eprintln!("[graphics] rand_s refused before the Agility SDK (errno {error})");
    }
}

/// Applies the SDK at `path` to the process's D3D12.
#[cfg(windows)]
fn apply(path: &CStr) -> Result<(), String> {
    use windows::core::PCSTR;
    use windows::Win32::Graphics::Direct3D12::{
        CLSID_D3D12SDKConfiguration, D3D12GetInterface, ID3D12DeviceFactory,
        ID3D12SDKConfiguration1,
    };
    prime_crt_random();
    let mut configuration: Option<ID3D12SDKConfiguration1> = None;
    // SAFETY: a CLSID constant and an out pointer to a local Option.
    unsafe { D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut configuration) }
        .map_err(|e| format!("this Windows has no device factories (D3D12GetInterface: {e})"))?;
    let configuration = configuration.ok_or("D3D12GetInterface gave no configuration")?;
    // SAFETY: `path` is NUL-terminated and outlives the call.
    let factory: ID3D12DeviceFactory =
        unsafe { configuration.CreateDeviceFactory(SDK_VERSION, PCSTR(path.as_ptr().cast())) }
            .map_err(|e| format!("CreateDeviceFactory({SDK_VERSION}, {path:?}): {e}"))?;
    // SAFETY: the factory was just made; no device exists yet.
    unsafe { factory.ApplyToGlobalState() }.map_err(|e| format!("ApplyToGlobalState: {e}"))?;
    // Kept for the process: the spec does not say whether the global state
    // holds the SDK the factory loaded once the factory is released.
    std::mem::forget(factory);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_switch::REGISTRY;

    fn switches(pairs: &[(&str, &str)]) -> Switches {
        Switches::from_vars(
            REGISTRY,
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())),
        )
        .unwrap()
    }

    /// A new empty folder of this test's own, absolute on every platform.
    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("anaconda-runtime-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// An absolute folder that is ASCII on every machine, for the tests
    /// that touch no files.
    fn absolute(name: &str) -> PathBuf {
        PathBuf::from(if cfg!(windows) { "C:\\" } else { "/" }).join(name)
    }

    fn never(_: &CStr) -> Result<(), String> {
        panic!("applied, but nothing should reach D3D12")
    }

    #[test]
    fn the_switch_folder_is_the_only_one_and_must_be_absolute() {
        let exe = Path::new("/exe");
        let work = Path::new("/work");
        let dir = absolute("sdk");
        assert_eq!(
            folders(Some(&dir), Some(exe), Some(work)),
            Ok(vec![dir.clone()])
        );
        let relative = folders(Some(Path::new("sdk")), Some(exe), Some(work)).unwrap_err();
        assert!(relative.contains("ANACONDA_AGILITY_SDK_DIR=sdk is not an absolute folder"));
    }

    #[test]
    fn the_exe_folder_comes_before_the_work_folder() {
        let (exe, work) = (Path::new("/exe"), Path::new("/work"));
        assert_eq!(
            folders(None, Some(exe), Some(work)),
            Ok(vec![exe.join("D3D12"), work.join("agility-sdk")])
        );
        assert_eq!(
            folders(None, None, Some(work)),
            Ok(vec![work.join("agility-sdk")])
        );
        assert_eq!(folders(None, None, None), Ok(vec![]));
    }

    #[test]
    fn the_sdk_path_ends_in_one_separator_and_is_ascii() {
        let dir = absolute("sdk");
        let one = sdk_path(&dir).unwrap();
        let text = one.to_str().unwrap();
        assert!(text.ends_with("sdk\\") && !text.ends_with("\\\\"), "{text}");
        let with_slash = PathBuf::from(format!("{}\\", dir.display()));
        assert_eq!(sdk_path(&with_slash).unwrap(), one);
        let wide = absolute("s\u{e9}dk");
        assert!(sdk_path(&wide).unwrap_err().contains("not an ASCII path"));
        assert!(sdk_path(Path::new("sdk"))
            .unwrap_err()
            .contains("not an absolute folder"));
    }

    #[test]
    fn off_reaches_nothing_and_counts_no_hatch() {
        let chosen = choose(&switches(&[(SWITCH, "0")]), None, never);
        assert_eq!(chosen, Selection::Off);
        let hatches = HatchTally::new();
        chosen.count(&hatches);
        assert_eq!(hatches.get(Hatch::InboxRuntime), 0);
    }

    #[test]
    fn no_files_reach_nothing_name_the_script_and_count_the_hatch() {
        let empty = scratch("empty");
        let chosen = choose(&switches(&[]), Some(&empty), never);
        let Selection::Inbox { why } = &chosen else {
            panic!("{chosen:?}")
        };
        assert!(why.contains("no D3D12Core.dll in"), "{why}");
        assert!(why.contains("tools/agility-sdk/fetch.py"), "{why}");
        let hatches = HatchTally::new();
        chosen.count(&hatches);
        assert_eq!(hatches.get(Hatch::InboxRuntime), 1);
        let nowhere = choose(&switches(&[]), None, never);
        assert!(nowhere.to_string().contains("set ANACONDA_AGILITY_SDK_DIR"));
    }

    #[test]
    fn the_first_folder_with_the_runtime_is_applied_and_a_refusal_says_why() {
        let exe = scratch("exe");
        if !exe.to_str().is_some_and(str::is_ascii) {
            // sdk_path refuses it, as the_sdk_path_ends_in_one_separator_and_is_ascii checks.
            eprintln!("skipped: the temp folder {} is not ASCII", exe.display());
            return;
        }
        let sdk = exe.join(EXE_SUBFOLDER);
        std::fs::create_dir_all(&sdk).unwrap();
        std::fs::write(sdk.join(CORE), b"synthetic").unwrap();
        let mut given = None;
        let chosen = choose(&switches(&[]), Some(&exe), |path| {
            given = Some(path.to_owned());
            Ok(())
        });
        assert_eq!(
            chosen,
            Selection::Agility {
                folder: sdk.clone()
            }
        );
        assert_eq!(given, Some(sdk_path(&sdk).unwrap()));
        let refused = choose(&switches(&[]), Some(&exe), |_| {
            Err("CreateDeviceFactory: refused".into())
        });
        assert_eq!(
            refused,
            Selection::Inbox {
                why: "CreateDeviceFactory: refused".into()
            }
        );
    }

    #[test]
    fn the_lines_say_which_runtime_runs() {
        let folder = PathBuf::from("<folder>");
        assert_eq!(
            Selection::Agility { folder }.to_string(),
            "[graphics] D3D12 runtime: Agility SDK 1.620.2 (version 620) from <folder>"
        );
        assert_eq!(
            Selection::Off.to_string(),
            "[graphics] D3D12 runtime: the OS's own (ANACONDA_AGILITY_SDK=0)"
        );
        assert_eq!(
            Selection::Inbox {
                why: "<why>".into()
            }
            .to_string(),
            "[graphics] D3D12 runtime: the OS's own; Agility SDK 1.620.2 not used: <why>"
        );
    }

    #[test]
    fn the_fetch_script_pins_the_same_release() {
        let script = include_str!("../../../tools/agility-sdk/fetch.py");
        assert!(script.contains(&format!("VERSION = \"{SDK_RELEASE}\"")));
        assert!(SDK_RELEASE.starts_with(&format!("1.{SDK_VERSION}.")));
    }
}
