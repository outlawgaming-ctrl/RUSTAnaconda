//! A folder of compiled shader code, keyed by the SHA-256 of everything a
//! compile depends on, so a process compiles each shader once across runs
//! (`ANACONDA_SHADER_CACHE_DIR`). CI keeps the folder between jobs: most
//! of a Windows test run was the compilers working through the same
//! generated HLSL again.
//!
//! Only successful compiles are kept. A file that cannot be read or
//! written is a miss, never an error: the cache can only save time.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Switch naming the folder; unset or empty keeps no cache.
pub const SHADER_CACHE_DIR_SWITCH: &str = "ANACONDA_SHADER_CACHE_DIR";

/// The folder of [`SHADER_CACHE_DIR_SWITCH`], read once a process.
fn folder() -> Option<&'static Path> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| {
            std::env::var_os(SHADER_CACHE_DIR_SWITCH)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .as_deref()
}

/// The key of one compile: each part is length-prefixed, so no two lists
/// of parts give the same bytes.
pub fn key(parts: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// The code kept under `key` in `folder`, if any.
pub fn get_in(folder: &Path, key: &str) -> Option<Vec<u8>> {
    std::fs::read(folder.join(key))
        .ok()
        .filter(|b| !b.is_empty())
}

/// Keeps `code` under `key` in `folder`: written to a file of this
/// process's own and renamed, so a reader in another process never sees
/// part of it.
pub fn put_in(folder: &Path, key: &str, code: &[u8]) {
    if std::fs::create_dir_all(folder).is_err() {
        return;
    }
    let part = folder.join(format!("{key}.{}.part", std::process::id()));
    if std::fs::write(&part, code).is_ok() && std::fs::rename(&part, folder.join(key)).is_err() {
        let _ = std::fs::remove_file(&part);
    }
}

/// The code `compile` gives for the compile `parts` name: from the
/// switch's folder when kept there, else compiled and kept.
pub fn cached<E>(
    parts: &[&[u8]],
    compile: impl FnOnce() -> Result<Vec<u8>, E>,
) -> Result<Vec<u8>, E> {
    let Some(folder) = folder() else {
        return compile();
    };
    let key = key(parts);
    if let Some(code) = get_in(folder, &key) {
        return Ok(code);
    }
    let code = compile()?;
    put_in(folder, &key, &code);
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_names_every_part_and_their_bounds() {
        assert_eq!(key(&[b"ab", b"c"]), key(&[b"ab", b"c"]));
        assert_ne!(key(&[b"ab", b"c"]), key(&[b"a", b"bc"]), "bounds");
        assert_ne!(key(&[b"ab", b"c"]), key(&[b"ab", b"d"]), "a part");
        assert_eq!(key(&[]).len(), 64);
    }

    #[test]
    fn code_put_is_got_back_and_a_missing_key_is_a_miss() {
        let folder = std::env::temp_dir().join(format!("shader-cache-{}", std::process::id()));
        let key = key(&[b"hlsl"]);
        assert_eq!(get_in(&folder, &key), None);
        put_in(&folder, &key, b"code");
        assert_eq!(get_in(&folder, &key).as_deref(), Some(&b"code"[..]));
        let left: Vec<_> = std::fs::read_dir(&folder).unwrap().collect();
        assert_eq!(left.len(), 1, "no part file left");
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
