//! DXC, the shader model 6 compiler, for the entries FXC does not finish
//! (docs/shader-draw-form.md §12.4 step 30). It is an external tool on the
//! user's machine: `dxcompiler.dll` is loaded at run time by full path,
//! `dxil.dll` from the same folder before it, and `DxcCreateInstance` is
//! called through the address the module gives, never through an import,
//! so the host starts without them. Nothing of DXC is linked or shipped.
//! Which entries go here and where the folder is found is decided in
//! [`crate::shader_compiler`].

use crate::shader_compiler::{
    folders, is_signed, kits_bin, newest_first, DXCOMPILER, DXC_DIR_SWITCH, DXC_LEAST_BYTES, DXIL,
};
use anaconda_switch::Switches;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use windows::core::{s, w, Error, Interface, HSTRING, PCWSTR};
use windows::Win32::Foundation::FARPROC;
use windows::Win32::Graphics::Direct3D::Dxc::{
    CLSID_DxcCompiler, DxcBuffer, DxcCreateInstanceProc, IDxcBlob, IDxcBlobUtf8, IDxcCompiler3,
    IDxcIncludeHandler, IDxcResult, DXC_ARG_IEEE_STRICTNESS, DXC_ARG_OPTIMIZATION_LEVEL0,
    DXC_CP_UTF8, DXC_OUT_ERRORS, DXC_OUT_OBJECT,
};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

/// The switch whose value is the least HLSL bytes an entry DXC compiles has.
const LEAST_BYTES_SWITCH: &str = "ANACONDA_DXC_LEAST_BYTES";

/// The environment variable naming the 32-bit program files folder, which
/// holds the Windows SDK.
const PROGRAM_FILES_X86: &str = "ProgramFiles(x86)";

/// The entry compiled once after loading: it tells whether the loaded
/// compiler gives signed containers before any long compile.
const PROBE: &str = "[numthreads(1, 1, 1)] void main() {}";

/// The probe's entry and profile.
const PROBE_ENTRY: &str = "main";
const PROBE_PROFILE: &str = "cs_6_0";

/// The stack of the thread each compile runs on, reserved, not committed:
/// the front end recurses on large sources, and a stack overflow would end
/// the whole run.
const DXC_STACK_BYTES: usize = 64 << 20;

/// DXC, loaded: how to make its compiler, and the folder it came from.
pub struct Dxc {
    /// `DxcCreateInstance` in the loaded module: always some.
    create: DxcCreateInstanceProc,
    folder: PathBuf,
}

/// DXC loaded for the process, or why it is not available; loaded at the
/// first call, which logs the folder used or the reason, once. A loaded
/// module is process state, as the compile workers are.
pub fn loaded() -> Result<&'static Dxc, &'static str> {
    static LOADED: OnceLock<Result<Dxc, String>> = OnceLock::new();
    LOADED
        .get_or_init(|| {
            let loaded = load();
            match &loaded {
                Ok(dxc) => eprintln!("[graphics] DXC loaded from {}", dxc.folder.display()),
                Err(e) => eprintln!("[graphics] DXC not available: {e}"),
            }
            loaded
        })
        .as_ref()
        .map_err(String::as_str)
}

/// The least HLSL bytes of an entry DXC compiles
/// (`ANACONDA_DXC_LEAST_BYTES`), read once; [`DXC_LEAST_BYTES`] when the
/// environment does not parse, which the host has already refused at
/// start.
pub fn least_bytes() -> usize {
    static LEAST: OnceLock<usize> = OnceLock::new();
    *LEAST.get_or_init(|| {
        Switches::from_env().map_or(DXC_LEAST_BYTES, |switches| {
            usize::try_from(switches.count(LEAST_BYTES_SWITCH)).unwrap_or(usize::MAX)
        })
    })
}

/// Finds, loads and probes DXC.
fn load() -> Result<Dxc, String> {
    let switches = Switches::from_env().map_err(|e| e.to_string())?;
    let switch_dir = switches.text(DXC_DIR_SWITCH).map(PathBuf::from);
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let kits = std::env::var_os(PROGRAM_FILES_X86).map(|pf| kits_bin(Path::new(&pf)));
    let versions = kits
        .as_deref()
        .and_then(|bin| std::fs::read_dir(bin).ok())
        .map(|entries| {
            newest_first(entries.filter_map(|entry| entry.ok()?.file_name().into_string().ok()))
        })
        .unwrap_or_default();
    let candidates = folders(
        switch_dir.as_deref(),
        exe_dir.as_deref(),
        kits.as_deref(),
        &versions,
    )?;
    let folder = candidates
        .into_iter()
        .find(|folder| folder.join(DXCOMPILER).is_file())
        .ok_or_else(|| match &switch_dir {
            Some(dir) => format!("no {DXCOMPILER} in {DXC_DIR_SWITCH}={}", dir.display()),
            None => format!(
                "no {DXCOMPILER} in the host's folder or a Windows SDK's bin\\<version>\\x64"
            ),
        })?;
    let dxc = Dxc::load_from(folder)?;
    dxc.compile(PROBE, PROBE_ENTRY, PROBE_PROFILE)
        .map_err(|e| format!("the probe entry: {e}"))?;
    Ok(dxc)
}

impl Dxc {
    /// Loads `dxil.dll`, then `dxcompiler.dll`, from `folder` by full path,
    /// so the DLL search path cannot put another file in their place. A
    /// later load of `dxil.dll` by name inside the compiler finds it
    /// loaded. The modules are never freed.
    fn load_from(folder: PathBuf) -> Result<Dxc, String> {
        let dxil = folder.join(DXIL);
        // Not an error yet: a compiler that signs without it is fine, and
        // the probe tells.
        // SAFETY: a full path; the module stays loaded for the process.
        let _ = unsafe { LoadLibraryW(&HSTRING::from(dxil.as_path())) };
        let compiler = folder.join(DXCOMPILER);
        // SAFETY: as above.
        let module = unsafe { LoadLibraryW(&HSTRING::from(compiler.as_path())) }
            .map_err(|e| format!("cannot load {}: {e}", compiler.display()))?;
        // SAFETY: `module` is loaded and never freed; the name is a
        // NUL-terminated literal.
        let address: FARPROC = unsafe { GetProcAddress(module, s!("DxcCreateInstance")) };
        // SAFETY: the export has DxcCreateInstance's signature, which
        // DxcCreateInstanceProc names; both are optional function
        // pointers of one size.
        let create = unsafe { std::mem::transmute::<FARPROC, DxcCreateInstanceProc>(address) };
        match create {
            Some(_) => Ok(Dxc { create, folder }),
            None => Err(format!("{} has no DxcCreateInstance", compiler.display())),
        }
    }

    /// The folder DXC was loaded from.
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// Compiles the `entry` of `hlsl` for the shader model 6 `profile` at
    /// `-O0` with IEEE strictness and HLSL 2018, into a signed DXIL container; the error
    /// holds the compiler's messages, or says the container is unsigned.
    /// Runs on a thread of its own with a [`DXC_STACK_BYTES`] stack,
    /// joined before it returns.
    pub fn compile(&self, hlsl: &str, entry: &str, profile: &str) -> Result<Vec<u8>, String> {
        // The folder names the SDK version, so a new compiler misses.
        let folder = self.folder.to_string_lossy();
        let parts: [&[u8]; 5] = [
            b"dxc O0 IEEE HV2018",
            folder.as_bytes(),
            entry.as_bytes(),
            profile.as_bytes(),
            hlsl.as_bytes(),
        ];
        crate::shader_cache::cached(&parts, || self.compile_on_own_thread(hlsl, entry, profile))
    }

    /// [`compile`](Dxc::compile) with DXC itself.
    fn compile_on_own_thread(
        &self,
        hlsl: &str,
        entry: &str,
        profile: &str,
    ) -> Result<Vec<u8>, String> {
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("dxc".into())
                .stack_size(DXC_STACK_BYTES)
                .spawn_scoped(scope, || self.compile_here(hlsl, entry, profile))
                .map_err(|e| format!("cannot start DXC's thread: {e}"))?
                .join()
                .unwrap_or_else(|_| Err("DXC's thread panicked".into()))
        })
    }

    /// [`compile`](Dxc::compile) on this thread, with a compiler of its
    /// own: one compiler is not safe for calls from two threads at once,
    /// and making one is cheap.
    fn compile_here(&self, hlsl: &str, entry: &str, profile: &str) -> Result<Vec<u8>, String> {
        let create = self.create.ok_or("DxcCreateInstance is missing")?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: the GUIDs are statics and `raw` a local out pointer.
        unsafe { create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut raw) }
            .ok()
            .map_err(|e| format!("cannot make DXC's compiler: {e}"))?;
        // SAFETY: the call succeeded, so `raw` is an IDxcCompiler3 whose
        // reference is ours.
        let compiler = unsafe { IDxcCompiler3::from_raw(raw) };
        let (entry, profile) = (HSTRING::from(entry), HSTRING::from(profile));
        let arguments = [
            w!("-E"),
            PCWSTR(entry.as_ptr()),
            w!("-T"),
            PCWSTR(profile.as_ptr()),
            // Pinned, as the compiler's default differs by its version. In
            // 2018 `?:`, `&&` and `||` evaluate both sides, as FXC's do; from
            // 2021 each is a branch, and two of DXC's passes go over the
            // whole entry again for every one whose value is not used
            // (docs/shader-draw-form.md §12.4 step 137).
            w!("-HV"),
            w!("2018"),
            DXC_ARG_OPTIMIZATION_LEVEL0,
            DXC_ARG_IEEE_STRICTNESS,
        ];
        let source = DxcBuffer {
            Ptr: hlsl.as_ptr().cast(),
            Size: hlsl.len(),
            Encoding: DXC_CP_UTF8.0,
        };
        // SAFETY: the source, the arguments and the strings they point to
        // outlive the call; no include handler is given.
        let result: IDxcResult =
            unsafe { compiler.Compile(&source, Some(&arguments), None::<&IDxcIncludeHandler>) }
                .map_err(|e| format!("DXC did not run: {e}"))?;
        // SAFETY: `result` is a live result.
        let status = unsafe { result.GetStatus() }.map_err(|e| e.to_string())?;
        if status.is_err() {
            return Err(format!(
                "{} {}",
                Error::from_hresult(status),
                messages(&result)
            ));
        }
        let mut object: Option<IDxcBlob> = None;
        // SAFETY: `object` is a local out pointer; no output name is asked.
        unsafe { result.GetOutput(DXC_OUT_OBJECT, std::ptr::null_mut(), &mut object) }
            .map_err(|e| format!("DXC gave no object: {e}"))?;
        let object = object.ok_or("DXC gave no object")?;
        // SAFETY: the blob owns this many bytes at this pointer while it
        // lives; they are copied before it drops.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                object.GetBufferPointer().cast::<u8>(),
                object.GetBufferSize(),
            )
        }
        .to_vec();
        match is_signed(&bytes)? {
            true => Ok(bytes),
            false => Err(format!(
                "{DXCOMPILER} at {} gives an unsigned container: {DXIL} was not loaded from that folder",
                self.folder.display()
            )),
        }
    }
}

/// The compiler's messages in `result`, or nothing.
fn messages(result: &IDxcResult) -> String {
    let mut errors: Option<IDxcBlobUtf8> = None;
    // SAFETY: `errors` is a local out pointer; no output name is asked.
    if unsafe { result.GetOutput(DXC_OUT_ERRORS, std::ptr::null_mut(), &mut errors) }.is_err() {
        return String::new();
    }
    errors.map_or_else(String::new, |text| {
        // SAFETY: the blob owns this many bytes of text at this pointer
        // while it lives; they are copied before it drops.
        let bytes = unsafe {
            std::slice::from_raw_parts(text.GetStringPointer().0, text.GetStringLength())
        };
        String::from_utf8_lossy(bytes).into_owned()
    })
}
