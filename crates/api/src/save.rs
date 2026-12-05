//! The console's game-save API (§5 step 11, "the rest, by frequency"),
//! served through the runtime's `QueryApiImpl`. Run 70: once its user was
//! set, the title's save manager opened its save provider, the runtime
//! refused the family, and the manager stayed failed for the run.
//!
//! The slots follow run 73's map of the title's 20 save thunks: the public
//! `XGameSave.h` order from `XGameSaveInitializeProvider` at slot 3, except
//! that the container calls run 13 `GetContainerInfo`, 14
//! `EnumerateContainerInfo`, 15 `EnumerateContainerInfoByName`, 16
//! `CreateContainer`, 17 `CloseContainer`, then 18 `EnumerateBlobInfo`,
//! 19 `EnumerateBlobInfoByName`, 20 `ReadBlobData`.
//!
//! Saves are read, never written, from `ANACONDA_SAVE_DIR`, laid out as
//! `<user id>/<configuration id>/<container>~<FNV-1a 64 of its name>/v<N>/`
//! with a `manifest` of length-prefixed strings (the container's name, its
//! display name, then its blob names) and one file per blob, named by its
//! place in that list. Each container's highest `v<N>` is read. Lookups,
//! listing containers and blobs, and blob reads are served; writing,
//! deleting and the quota stay refused and counted.

use crate::runtime::{table, Interface, E_INVALIDARG, SLOTS, S_OK};
use crate::sound::guid;
use crate::xasync::{self, Block};
use anaconda_measure::Hatch;
use anaconda_native::with_run;
use std::ffi::{c_char, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// The save family's provider and interface.
pub(crate) const SAVE: ([u8; 16], [u8; 16]) = (
    guid("704C3F58-E629-4CC2-B197-30511B996FE2"),
    guid("1BFFF3AF-F14A-40A3-8E35-9ADA906593F9"),
);
/// The pair whose slot 3 gives the title its id, which the save manager
/// builds its configuration id from (run 70).
pub(crate) const TITLE_ID: ([u8; 16], [u8; 16]) = (
    guid("973A344E-24BF-4D0F-8457-56C534892B29"),
    guid("2549F142-6419-4A06-97B5-931AAB7C2F34"),
);

/// The title id the host reports when the title's package has none.
const FALLBACK_ID: u32 = 0x4e41_4341;

/// The title id from `MicrosoftGame.config` in the title's folder, which
/// the save manager builds its configuration id from: the hex digits after
/// the first `TitleId`, as element or attribute.
fn title_id_from(config: &str) -> Option<u32> {
    let rest = &config[config.find("TitleId")? + "TitleId".len()..];
    let digits = rest.trim_start_matches(['>', '=', '"', '\'', ' ']);
    let end = digits.find(|c: char| !c.is_ascii_hexdigit())?;
    u32::from_str_radix(&digits[..end], 16).ok()
}

/// The title's id, read once.
fn id() -> u32 {
    static ID: OnceLock<u32> = OnceLock::new();
    *ID.get_or_init(|| {
        with_run(|r| r.game_dir().map(|d| d.join("MicrosoftGame.config")))
            .flatten()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|c| title_id_from(&c))
            .unwrap_or(FALLBACK_ID)
    })
}

/// The one provider's handle: only its address is used.
static PROVIDER: u8 = 0;

fn provider() -> usize {
    std::ptr::addr_of!(PROVIDER) as usize
}

/// `XGameGetXboxTitleId(id)` (slot 3).
extern "win64" fn title_id(_: *const Interface, out: *mut u32) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's out-pointer.
    unsafe { out.write_unaligned(id()) };
    S_OK
}

/// The configuration id the provider was opened with.
static CONFIGURATION: Mutex<Option<String>> = Mutex::new(None);

/// The folder of the one user's saves under `configuration`, when
/// `ANACONDA_SAVE_DIR` is set.
fn folder() -> Option<PathBuf> {
    static ROOT: OnceLock<Option<PathBuf>> = OnceLock::new();
    let root = ROOT.get_or_init(|| {
        let switches = anaconda_switch::Switches::from_env().ok()?;
        switches.text("ANACONDA_SAVE_DIR").map(PathBuf::from)
    });
    let configuration = CONFIGURATION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()?;
    Some(
        root.as_ref()?
            .join(format!("{:016X}", crate::user::ID))
            .join(configuration),
    )
}

/// `XGameSaveInitializeProviderAsync(user, configuration, sync_on_demand,
/// block)` (slot 4): accepted, the block completed as the console's thread
/// pool would. Counted: nothing saved through it is kept.
extern "win64" fn initialize_provider_async(
    _: *const Interface,
    _user: usize,
    configuration: *const c_char,
    _sync_on_demand: u8,
    block: *mut Block,
) -> i32 {
    if block.is_null() || configuration.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's string.
    let text = unsafe { CStr::from_ptr(configuration) }
        .to_string_lossy()
        .into_owned();
    *CONFIGURATION.lock().unwrap_or_else(|e| e.into_inner()) = Some(text);
    with_run(|r| r.hatches.add(Hatch::SaveNotKept));
    xasync::complete(block)
}

/// `XGameSaveInitializeProviderResult(block, provider)` (slot 5).
extern "win64" fn initialize_provider_result(
    _: *const Interface,
    _block: *const Block,
    out: *mut usize,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's out-pointer.
    unsafe { out.write_unaligned(provider()) };
    S_OK
}

/// `XGameSaveCloseProvider(provider)` (slot 6): nothing to free.
extern "win64" fn close_provider(_: *const Interface, _provider: usize) -> i32 {
    S_OK
}

/// The 64-bit FNV-1a hash of `name`, which names its container's folder.
fn fnv1a64(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The newest version folder of container `name` in `folder`.
fn version(folder: &Path, name: &str) -> Option<PathBuf> {
    let dir = folder.join(format!("{name}~{:016x}", fnv1a64(name)));
    let newest = std::fs::read_dir(&dir)
        .ok()?
        .filter_map(|e| {
            e.ok()?
                .file_name()
                .to_str()?
                .strip_prefix('v')?
                .parse::<u64>()
                .ok()
        })
        .max()?;
    Some(dir.join(format!("v{newest}")))
}

/// A version folder's blobs: each name with its file, from the manifest.
fn blobs(version: &Path) -> Vec<(String, PathBuf)> {
    let Ok(manifest) = std::fs::read(version.join("manifest")) else {
        return Vec::new();
    };
    let mut strings = Vec::new();
    let mut rest = manifest.as_slice();
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let len = u32::from_le_bytes(*len) as usize;
        let Some(text) = tail.get(..len) else { break };
        strings.push(String::from_utf8_lossy(text).into_owned());
        rest = &tail[len..];
    }
    strings
        .into_iter()
        .skip(2)
        .enumerate()
        .map(|(i, name)| (name, version.join(i.to_string())))
        .collect()
}

/// An open container: its version folder, if it has one on disk.
struct Container {
    version: Option<PathBuf>,
}

/// `XGameSaveContainerInfo`, as the title reads it.
#[repr(C)]
struct Info {
    name: *const c_char,
    display_name: *const c_char,
    blob_count: u32,
    total_size: u64,
    last_modified: i64,
    needs_sync: u8,
}

type InfoCallback = extern "win64" fn(*const Info, usize) -> u8;

/// `XGameSaveGetContainerInfo(provider, name, context, callback)` (slot
/// 13): the callback once, for the container named exactly `name`, if it
/// is on disk (run 73: any other name fails the title's lookup).
extern "win64" fn get_container_info(
    _: *const Interface,
    _provider: usize,
    name: *const c_char,
    context: usize,
    callback: Option<InfoCallback>,
) -> i32 {
    let (Some(callback), false) = (callback, name.is_null()) else {
        return E_INVALIDARG;
    };
    // SAFETY: the title's string.
    let text = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    if let Some(version) = folder().and_then(|f| version(&f, &text)) {
        callback(&info(&version, name), context);
    }
    S_OK
}

/// The info of the container `name` whose newest version is `version`.
fn info(version: &Path, name: *const c_char) -> Info {
    let blobs = blobs(version);
    let sizes = blobs.iter().filter_map(|(_, p)| std::fs::metadata(p).ok());
    let modified = std::fs::metadata(version)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs() as i64);
    Info {
        name,
        display_name: name,
        blob_count: blobs.len() as u32,
        total_size: sizes.map(|m| m.len()).sum(),
        last_modified: modified,
        needs_sync: 0,
    }
}

/// The names of the containers in `folder` that have a version, sorted.
fn containers(folder: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .filter_map(|e| {
            let file = e.ok()?.file_name();
            let (name, hash) = file.to_str()?.rsplit_once('~')?;
            (hash == format!("{:016x}", fnv1a64(name))).then(|| name.to_owned())
        })
        .filter(|name| version(folder, name).is_some())
        .collect();
    names.sort();
    names
}

/// `XGameSaveEnumerateContainerInfo(provider, context, callback)` (slot
/// 14): the callback once per container on disk, until it returns false
/// (static 111: without it the title's save load ends failed).
extern "win64" fn enumerate_container_info(
    _: *const Interface,
    _provider: usize,
    context: usize,
    callback: Option<InfoCallback>,
) -> i32 {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let Some(folder) = folder() else {
        return S_OK;
    };
    for name in containers(&folder) {
        let (Some(version), Ok(text)) = (version(&folder, &name), CString::new(name)) else {
            continue;
        };
        if callback(&info(&version, text.as_ptr()), context) == 0 {
            break;
        }
    }
    S_OK
}

/// `XGameSaveBlobInfo`.
#[repr(C)]
struct BlobInfo {
    name: *const c_char,
    size: u32,
}

type BlobCallback = extern "win64" fn(*const BlobInfo, usize) -> u8;

/// `XGameSaveEnumerateBlobInfoByName(container, prefix, context,
/// callback)` (slot 19): the callback once per blob whose name begins with
/// `prefix` (every blob for a null one), until it returns false.
extern "win64" fn enumerate_blob_info_by_name(
    _: *const Interface,
    container: *const Container,
    prefix: *const c_char,
    context: usize,
    callback: Option<BlobCallback>,
) -> i32 {
    let (Some(callback), false) = (callback, container.is_null()) else {
        return E_INVALIDARG;
    };
    let prefix = if prefix.is_null() {
        String::new()
    } else {
        // SAFETY: the title's string.
        unsafe { CStr::from_ptr(prefix) }
            .to_string_lossy()
            .into_owned()
    };
    // SAFETY: an open container.
    let version = unsafe { &*container }.version.as_deref();
    for (name, path) in version.map(blobs).unwrap_or_default() {
        let (true, Ok(text)) = (name.starts_with(&prefix), CString::new(name)) else {
            continue;
        };
        let size = std::fs::metadata(path).map_or(0, |m| m.len() as u32);
        let info = BlobInfo {
            name: text.as_ptr(),
            size,
        };
        if callback(&info, context) == 0 {
            break;
        }
    }
    S_OK
}

/// `XGameSaveCreateContainer(provider, name, out)` (slot 16): the
/// container on disk, or an empty one.
extern "win64" fn create_container(
    _: *const Interface,
    _provider: usize,
    name: *const c_char,
    out: *mut usize,
) -> i32 {
    if name.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's string.
    let text = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let version = folder().and_then(|f| version(&f, &text));
    let handle = Box::into_raw(Box::new(Container { version })) as usize;
    // SAFETY: the title's out-pointer.
    unsafe { out.write_unaligned(handle) };
    S_OK
}

/// `XGameSaveCloseContainer(container)` (slot 17).
extern "win64" fn close_container(_: *const Interface, container: *mut Container) {
    if !container.is_null() {
        // SAFETY: a handle `create_container` made, closed once.
        drop(unsafe { Box::from_raw(container) });
    }
}

/// The result of a blob read, in the one buffer the title frees: an
/// 0x18-byte entry per blob ({name, u32 size, data}), then the names and
/// the data. Pointers hold offsets from the buffer, until `relocate`.
fn layout(found: &[(CString, Vec<u8>)]) -> Vec<u8> {
    let mut out = vec![0u8; found.len() * 0x18];
    for (i, (name, data)) in found.iter().enumerate() {
        let entry = i * 0x18;
        let at = (out.len() as u64).to_le_bytes();
        out[entry..entry + 8].copy_from_slice(&at);
        out.extend_from_slice(name.as_bytes_with_nul());
        out[entry + 8..entry + 0xc].copy_from_slice(&(data.len() as u32).to_le_bytes());
        let at = (out.len() as u64).to_le_bytes();
        out[entry + 0x10..entry + 0x18].copy_from_slice(&at);
        out.extend_from_slice(data);
    }
    out
}

/// Turns `layout`'s offsets into addresses at `base`; the entry count.
fn relocate(buffer: &mut [u8], base: u64) -> u32 {
    let Some(first) = buffer.first_chunk::<8>() else {
        return 0;
    };
    let count = u64::from_le_bytes(*first) as usize / 0x18;
    for i in 0..count {
        for field in [i * 0x18, i * 0x18 + 0x10] {
            let slot: &mut [u8; 8] = (&mut buffer[field..field + 8]).try_into().unwrap();
            *slot = (u64::from_le_bytes(*slot) + base).to_le_bytes();
        }
    }
    count as u32
}

/// `XGameSaveReadBlobDataAsync(container, names, count, block)` (slot
/// 21): the named blobs on disk, and only those (run 73: a header-only
/// read fails if it gets both). A blob not on disk is left out.
extern "win64" fn read_blob_data_async(
    _: *const Interface,
    container: *const Container,
    names: *const *const c_char,
    count: u32,
    block: *mut Block,
) -> i32 {
    if container.is_null() || block.is_null() || (names.is_null() && count != 0) {
        return E_INVALIDARG;
    }
    // SAFETY: an open container and the title's array of `count` names.
    let found = unsafe { read_named(&*container, names, count) };
    xasync::complete_with(block, layout(&found))
}

/// The blobs of `container` named in the title's array of `count` names,
/// with their bytes; a name not on disk is left out.
///
/// # Safety
/// `names` holds `count` pointers, each null or a string.
unsafe fn read_named(
    container: &Container,
    names: *const *const c_char,
    count: u32,
) -> Vec<(CString, Vec<u8>)> {
    if count == 0 {
        return Vec::new();
    }
    // SAFETY: the caller's promise.
    let names = unsafe { std::slice::from_raw_parts(names, count as usize) };
    let on_disk = container.version.as_deref().map(blobs).unwrap_or_default();
    names
        .iter()
        .filter(|n| !n.is_null())
        // SAFETY: the title's strings.
        .map(|&n| unsafe { CStr::from_ptr(n) }.to_owned())
        .filter_map(|n| {
            let text = n.to_str().ok()?;
            let (_, path) = on_disk.iter().find(|(b, _)| b == text)?;
            Some((n.clone(), std::fs::read(path).ok()?))
        })
        .collect()
}

/// `XGameSaveReadBlobData(container, names, count, size, buffer)` (slot
/// 20): slot 21's read, at once, into the title's buffer; `count` holds
/// the number of names in and of blobs read out.
extern "win64" fn read_blob_data(
    _: *const Interface,
    container: *const Container,
    names: *const *const c_char,
    count: *mut u32,
    size: usize,
    buffer: *mut u8,
) -> i32 {
    if container.is_null() || count.is_null() || buffer.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's in-out count.
    let wanted = unsafe { count.read_unaligned() };
    if names.is_null() && wanted != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: an open container and the title's array of `wanted` names.
    let mut result = layout(&unsafe { read_named(&*container, names, wanted) });
    if size < result.len() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    let n = relocate(&mut result, buffer as u64);
    // SAFETY: the title's buffer of `size` bytes, and its out-count.
    unsafe {
        std::ptr::copy_nonoverlapping(result.as_ptr(), buffer, result.len());
        count.write_unaligned(n);
    }
    S_OK
}

/// `XGameSaveReadBlobDataResult(block, size, buffer, count)` (slot 22):
/// the read's blobs in the title's buffer.
extern "win64" fn read_blob_data_result(
    _: *const Interface,
    block: *mut Block,
    size: usize,
    buffer: *mut u8,
    count: *mut u32,
) -> i32 {
    let Some(mut result) = xasync::take_result(block) else {
        return E_INVALIDARG;
    };
    if buffer.is_null() || size < result.len() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    let n = relocate(&mut result, buffer as u64);
    // SAFETY: the title's buffer of `size` bytes.
    unsafe { std::ptr::copy_nonoverlapping(result.as_ptr(), buffer, result.len()) };
    if !count.is_null() {
        // SAFETY: the title's out-pointer.
        unsafe { count.write_unaligned(n) };
    }
    S_OK
}

/// `E_NOT_SUFFICIENT_BUFFER`.
const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007a_u32 as i32;

/// The save interface.
pub(crate) fn interface() -> &'static Interface {
    static METHODS: OnceLock<[usize; SLOTS]> = OnceLock::new();
    static OBJECT: OnceLock<Interface> = OnceLock::new();
    OBJECT.get_or_init(|| Interface {
        methods: METHODS.get_or_init(|| {
            table(&[
                (4, initialize_provider_async as *const ()),
                (5, initialize_provider_result as *const ()),
                (6, close_provider as *const ()),
                (13, get_container_info as *const ()),
                (14, enumerate_container_info as *const ()),
                (16, create_container as *const ()),
                (17, close_container as *const ()),
                (19, enumerate_blob_info_by_name as *const ()),
                (20, read_blob_data as *const ()),
                (21, read_blob_data_async as *const ()),
                (22, read_blob_data_result as *const ()),
            ])
        }),
    })
}

/// The title-id interface.
pub(crate) fn title_id_interface() -> &'static Interface {
    static METHODS: OnceLock<[usize; SLOTS]> = OnceLock::new();
    static OBJECT: OnceLock<Interface> = OnceLock::new();
    OBJECT.get_or_init(|| Interface {
        methods: METHODS.get_or_init(|| table(&[(3, title_id as *const ())])),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;
    use std::sync::mpsc;
    use std::sync::Mutex;
    use std::time::Duration;

    /// Calls slot `i` of `object` as `F`.
    fn method<F: Copy>(object: &Interface, i: usize) -> F {
        // SAFETY: the test names the method's own signature.
        unsafe { std::mem::transmute_copy(&object.methods[i]) }
    }

    static DONE: Mutex<Option<mpsc::Sender<usize>>> = Mutex::new(None);

    /// The title's open routine, cut down: read the provider, report it.
    extern "win64" fn routine(block: *mut Block) {
        let result: extern "win64" fn(*const Interface, *const Block, *mut usize) -> i32 =
            method(interface(), 5);
        let mut p = 0;
        assert_eq!(result(interface(), block, &mut p), S_OK);
        DONE.lock().unwrap().clone().unwrap().send(p).unwrap();
    }

    #[test]
    fn the_provider_opens_on_another_thread_and_closes() {
        let (send, receive) = mpsc::channel();
        *DONE.lock().unwrap() = Some(send);
        let block = Box::leak(Box::new(Block {
            callback: Some(routine),
            ..Block::default()
        }));
        let open: extern "win64" fn(*const Interface, usize, *const c_char, u8, *mut Block) -> i32 =
            method(interface(), 4);
        assert_eq!(open(interface(), 1, c"x".as_ptr(), 0, block), S_OK);
        let p = receive.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(p, provider());
        let close: extern "win64" fn(*const Interface, usize) -> i32 = method(interface(), 6);
        assert_eq!(close(interface(), p), S_OK);
    }

    #[test]
    fn the_runtime_hands_out_the_save_and_title_id_interfaces() {
        // SAFETY: `QueryApiImpl`'s own signature.
        let query: extern "win64" fn(*const [u8; 16], *const [u8; 16], *mut *const c_void) -> i32 =
            unsafe { std::mem::transmute(crate::runtime::proc("QueryApiImpl")) };
        let mut out: *const c_void = std::ptr::null();
        assert_eq!(query(&SAVE.0, &SAVE.1, &mut out), S_OK);
        assert_eq!(out, (interface() as *const Interface).cast());
        assert_eq!(query(&TITLE_ID.0, &TITLE_ID.1, &mut out), S_OK);
        let id: extern "win64" fn(*const Interface, *mut u32) -> i32 =
            method(title_id_interface(), 3);
        let mut v = 0;
        assert_eq!(id(title_id_interface(), &mut v), S_OK);
        assert_eq!(v, FALLBACK_ID, "no run, so no package");
    }

    #[test]
    fn the_title_id_comes_from_the_package_config() {
        assert_eq!(
            title_id_from("<Game><TitleId>1234ABCD</TitleId></Game>"),
            Some(0x1234_abcd)
        );
        assert_eq!(
            title_id_from("<Game TitleId=\"00C0FFEE\">"),
            Some(0x00c0_ffee)
        );
        assert_eq!(title_id_from("<Game></Game>"), None);
    }

    #[test]
    fn container_folders_are_named_by_fnv1a() {
        assert_eq!(fnv1a64("Player"), 0x333d_c56d_dffd_8ea0);
        assert_eq!(fnv1a64("SettingsProfileSettings"), 0x0b4e_25fc_a062_68d0);
    }

    /// A save folder in the temp dir, named by `tag`, with one container, `Box`, at v2 and v10.
    fn folder_with_a_container(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("anaconda-save-{tag}-{}", std::process::id()));
        let dir = root.join(format!("Box~{:016x}", fnv1a64("Box")));
        for v in ["v2", "v10"] {
            std::fs::create_dir_all(dir.join(v)).unwrap();
        }
        let mut manifest = Vec::new();
        for s in ["Box", "Box", "Data", "Header"] {
            manifest.extend_from_slice(&(s.len() as u32).to_le_bytes());
            manifest.extend_from_slice(s.as_bytes());
        }
        std::fs::write(dir.join("v10/manifest"), manifest).unwrap();
        std::fs::write(dir.join("v10/0"), b"data!").unwrap();
        std::fs::write(dir.join("v10/1"), b"hdr").unwrap();
        root
    }

    #[test]
    fn a_read_gives_only_the_named_blobs_of_the_newest_version() {
        let root = folder_with_a_container("read");
        let v = version(&root, "Box").unwrap();
        assert!(v.ends_with("v10"));
        assert_eq!(version(&root, "Other"), None);
        let names: Vec<_> = blobs(&v).into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["Data", "Header"]);

        let container = Container { version: Some(v) };
        let block = Box::leak(Box::<Block>::default());
        let read: extern "win64" fn(
            *const Interface,
            *const Container,
            *const *const c_char,
            u32,
            *mut Block,
        ) -> i32 = method(interface(), 21);
        let wanted = [c"Header".as_ptr(), c"Missing".as_ptr()];
        assert_eq!(
            read(interface(), &container, wanted.as_ptr(), 2, block),
            S_OK
        );

        let mut buffer = vec![0u8; 0x18 + 7 + 3];
        let result: extern "win64" fn(
            *const Interface,
            *mut Block,
            usize,
            *mut u8,
            *mut u32,
        ) -> i32 = method(interface(), 22);
        let mut count = 0;
        let base = buffer.as_mut_ptr();
        assert_eq!(
            result(interface(), block, buffer.len(), base, &mut count),
            S_OK
        );
        assert_eq!(count, 1);
        let at = |o: usize| {
            u64::from_le_bytes(buffer[o..o + 8].try_into().unwrap()) as usize - base as usize
        };
        assert_eq!(&buffer[at(0)..at(0) + 7], b"Header\0");
        assert_eq!(&buffer[8..12], &3u32.to_le_bytes());
        assert_eq!(&buffer[at(0x10)..at(0x10) + 3], b"hdr");
        std::fs::remove_dir_all(root).unwrap();
    }

    static SEEN: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());

    extern "win64" fn note_blob(info: *const BlobInfo, _: usize) -> u8 {
        // SAFETY: the stand-in's info, alive for the call.
        let info = unsafe { &*info };
        let name = unsafe { CStr::from_ptr(info.name) }
            .to_string_lossy()
            .into_owned();
        SEEN.lock().unwrap().push((name, info.size));
        1
    }

    #[test]
    fn containers_blobs_and_a_direct_read_are_listed_from_disk() {
        let root = folder_with_a_container("list");
        std::fs::create_dir_all(root.join("Stray~0000000000000000/v1")).unwrap();
        std::fs::create_dir_all(root.join(format!("Empty~{:016x}", fnv1a64("Empty")))).unwrap();
        assert_eq!(containers(&root), ["Box"]);

        let container = Container {
            version: version(&root, "Box"),
        };
        let by_name: extern "win64" fn(
            *const Interface,
            *const Container,
            *const c_char,
            usize,
            Option<BlobCallback>,
        ) -> i32 = method(interface(), 19);
        assert_eq!(
            by_name(interface(), &container, c"Hea".as_ptr(), 0, Some(note_blob)),
            S_OK
        );
        assert_eq!(*SEEN.lock().unwrap(), [("Header".to_owned(), 3)]);

        let read: extern "win64" fn(
            *const Interface,
            *const Container,
            *const *const c_char,
            *mut u32,
            usize,
            *mut u8,
        ) -> i32 = method(interface(), 20);
        let wanted = [c"Data".as_ptr()];
        let mut count = 1;
        let mut small = [0u8; 4];
        assert_eq!(
            read(
                interface(),
                &container,
                wanted.as_ptr(),
                &mut count,
                4,
                small.as_mut_ptr()
            ),
            E_NOT_SUFFICIENT_BUFFER
        );
        let mut buffer = vec![0u8; 0x18 + 5 + 5];
        assert_eq!(
            read(
                interface(),
                &container,
                wanted.as_ptr(),
                &mut count,
                buffer.len(),
                buffer.as_mut_ptr()
            ),
            S_OK
        );
        assert_eq!(count, 1);
        assert_eq!(&buffer[8..12], &5u32.to_le_bytes());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_empty_read_has_no_entries() {
        let mut empty = layout(&[]);
        assert_eq!(relocate(&mut empty, 0x1000), 0);
    }
}
