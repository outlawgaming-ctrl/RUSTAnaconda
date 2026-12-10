//! The host's own caches under a bound (docs/shader-draw-form.md §12.4 step
//! 67.13), decided without a GPU: which host pipeline states to let go
//! ([`PipelinesKept`]) and the compiled code of draw entries kept in memory
//! up to a number of bytes, the rest in a spill file ([`CodeStore`]).
//! Both only drop data the host can make again; the counts they keep go on
//! the `[measure]` lines.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::hash::Hash;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Bytes in a MiB.
const BYTES_PER_MIB: u64 = 1 << 20;

/// The bytes a MiB switch's value `mib` keeps, `default` MiB for 0.
pub fn mib_bound(mib: u64, default: u64) -> usize {
    let mib = if mib == 0 { default } else { mib };
    usize::try_from(mib.saturating_mul(BYTES_PER_MIB)).unwrap_or(usize::MAX)
}

/// The switch capping the live host graphics pipeline states.
pub const PIPELINES_KEPT_SWITCH: &str = "ANACONDA_PIPELINES_KEPT";
/// Its default, also read for 0.
pub const PIPELINES_KEPT_DEFAULT: u64 = 8192;
/// The switch bounding the MiB of compiled draw entry code kept in memory.
pub const COMPILED_CODE_SWITCH: &str = "ANACONDA_COMPILED_CODE_MIB";
/// Its default, also read for 0.
pub const COMPILED_CODE_MIB_DEFAULT: u64 = 128;
/// The switch bounding the MiB of compute entry text compiling.
pub const COMPILE_TEXT_SWITCH: &str = "ANACONDA_COMPILE_TEXT_MIB";
/// Its default, also read for 0.
pub const COMPILE_TEXT_MIB_DEFAULT: u64 = 128;

/// The host pipeline states kept, by number, with the execute each was last
/// asked for in: past the cap the least recently asked-for are let go,
/// never one asked for in the current execute. Letting go only drops the
/// cache's handle: a list the GPU has not run yet holds its own.
#[derive(Debug)]
pub struct PipelinesKept {
    cap: usize,
    last: HashMap<usize, u64>,
    order: BTreeSet<(u64, usize)>,
}

impl PipelinesKept {
    /// None kept, at most `cap` past an execute.
    pub fn new(cap: usize) -> PipelinesKept {
        PipelinesKept {
            cap,
            last: HashMap::new(),
            order: BTreeSet::new(),
        }
    }

    /// Pipeline `n` was asked for (made, found or made again) in `execute`.
    pub fn asked(&mut self, n: usize, execute: u64) {
        if let Some(was) = self.last.insert(n, execute) {
            self.order.remove(&(was, n));
        }
        self.order.insert((execute, n));
    }

    /// How many are kept.
    pub fn len(&self) -> usize {
        self.last.len()
    }

    /// Whether none is kept.
    pub fn is_empty(&self) -> bool {
        self.last.is_empty()
    }

    /// The pipelines to let go now, the current execute being `execute`:
    /// the oldest asked for, while more than the cap are kept; forgotten
    /// here. With whether the cap still does not hold, as all left were
    /// asked for in this execute.
    pub fn over(&mut self, execute: u64) -> (Vec<usize>, bool) {
        let mut dropped = Vec::new();
        while self.last.len() > self.cap {
            match self.order.first().copied() {
                Some((at, n)) if at < execute => {
                    self.order.remove(&(at, n));
                    self.last.remove(&n);
                    dropped.push(n);
                }
                _ => return (dropped, true),
            }
        }
        (dropped, false)
    }
}

/// What a [`CodeStore`] holds and did, for the `[measure]` lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodeCounts {
    /// Blobs in memory.
    pub entries: usize,
    /// Their bytes.
    pub bytes: usize,
    /// Bytes written to the spill file.
    pub spilled: u64,
    /// Blobs read back from it.
    pub reread: u64,
    /// Blobs kept in memory past the bound because the spill file could
    /// not be written.
    pub spill_failed: u64,
}

/// Compiled code by key, kept in memory up to a bound of bytes, least
/// recently used first out to a spill file of this run, and read back from
/// it when asked for again. The file is in the system's temporary folder,
/// is only appended to, and is deleted when the store is dropped. A blob
/// the file cannot take stays in memory, counted.
// shortcut: the spill file only grows, by the distinct code of the run; reuse freed spans if a run shows it large.
pub struct CodeStore<K> {
    bound: usize,
    held: HashMap<K, (Arc<[u8]>, u64)>,
    order: BTreeMap<u64, K>,
    next: u64,
    spilled_at: HashMap<K, (u64, usize)>,
    file: Spill,
    counts: CodeCounts,
}

/// The spill file: not made yet, open with its length, or refused.
enum Spill {
    NotMade,
    Open(File, PathBuf, u64),
    Refused,
}

impl<K: Hash + Eq + Clone> CodeStore<K> {
    /// Empty, keeping at most `bound` bytes in memory (the newest blob is
    /// always kept).
    pub fn new(bound: usize) -> CodeStore<K> {
        CodeStore {
            bound,
            held: HashMap::new(),
            order: BTreeMap::new(),
            next: 0,
            spilled_at: HashMap::new(),
            file: Spill::NotMade,
            counts: CodeCounts::default(),
        }
    }

    /// What it holds and did.
    pub fn counts(&self) -> CodeCounts {
        self.counts
    }

    /// Keeps `code` for `key` as the newest, then spills the oldest while
    /// over the bound.
    pub fn insert(&mut self, key: K, code: Arc<[u8]>) {
        let stamp = self.stamp();
        self.counts.bytes += code.len();
        self.counts.entries += 1;
        if let Some((was, at)) = self.held.insert(key.clone(), (code, stamp)) {
            self.order.remove(&at);
            self.counts.bytes -= was.len();
            self.counts.entries -= 1;
        }
        self.order.insert(stamp, key);
        self.spill_over();
    }

    /// The code kept for `key`, read back from the spill file if it went
    /// there (and kept in memory again as the newest); `None` for a key
    /// never inserted, an error when the file cannot be read.
    pub fn get(&mut self, key: &K) -> Option<Result<Arc<[u8]>, String>> {
        if let Some((code, at)) = self.held.get(key) {
            let (code, at) = (code.clone(), *at);
            self.order.remove(&at);
            let stamp = self.stamp();
            self.held.get_mut(key).expect("held").1 = stamp;
            self.order.insert(stamp, key.clone());
            return Some(Ok(code));
        }
        let (offset, length) = *self.spilled_at.get(key)?;
        let Spill::Open(file, path, _) = &mut self.file else {
            return Some(Err("the compiled code's spill file is gone".into()));
        };
        let mut code = vec![0; length];
        let read = file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| file.read_exact(&mut code));
        if let Err(e) = read {
            return Some(Err(format!("cannot read {}: {e}", path.display())));
        }
        self.counts.reread += 1;
        let code: Arc<[u8]> = code.into();
        self.insert(key.clone(), code.clone());
        Some(Ok(code))
    }

    /// The next use's stamp.
    fn stamp(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    /// Moves the oldest blobs to the spill file while the bytes in memory
    /// are over the bound, the newest always kept.
    fn spill_over(&mut self) {
        while self.counts.bytes > self.bound && self.held.len() > 1 {
            let Some((&at, key)) = self.order.first_key_value() else {
                return;
            };
            let key = key.clone();
            let code = &self.held[&key].0;
            if !self.spilled_at.contains_key(&key) {
                match self.append(code.clone()) {
                    Some(place) => {
                        self.spilled_at.insert(key.clone(), place);
                    }
                    None => {
                        self.counts.spill_failed += 1;
                        return;
                    }
                }
            }
            self.order.remove(&at);
            let (code, _) = self.held.remove(&key).expect("ordered");
            self.counts.bytes -= code.len();
            self.counts.entries -= 1;
        }
    }

    /// Appends `code` to the spill file, made at the first call: where it
    /// went, or `None` when the file cannot take it.
    fn append(&mut self, code: Arc<[u8]>) -> Option<(u64, usize)> {
        if let Spill::NotMade = self.file {
            self.file = match spill_file() {
                Ok((file, path)) => Spill::Open(file, path, 0),
                Err(e) => {
                    eprintln!("[graphics] compiled code stays in memory: no spill file: {e}");
                    Spill::Refused
                }
            };
        }
        let Spill::Open(file, path, length) = &mut self.file else {
            return None;
        };
        let written = file
            .seek(SeekFrom::Start(*length))
            .and_then(|_| file.write_all(&code));
        if let Err(e) = written {
            eprintln!("[graphics] cannot spill to {}: {e}", path.display());
            return None;
        }
        let at = *length;
        *length += code.len() as u64;
        self.counts.spilled += code.len() as u64;
        Some((at, code.len()))
    }
}

impl<K> Drop for CodeStore<K> {
    fn drop(&mut self) {
        if let Spill::Open(_, path, _) = &self.file {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// A new spill file of this process in the system's temporary folder.
fn spill_file() -> std::io::Result<(File, PathBuf)> {
    static MADE: AtomicU64 = AtomicU64::new(0);
    let n = MADE.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "anaconda-compiled-code-{}-{n}.bin",
        std::process::id()
    ));
    let file = File::options()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)?;
    Ok((file, path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_least_recently_asked_pipelines_go_first_never_this_executes() {
        let mut kept = PipelinesKept::new(2);
        kept.asked(0, 1);
        kept.asked(1, 1);
        kept.asked(2, 2);
        kept.asked(0, 2);
        assert_eq!(kept.over(3), (vec![1], false), "1 is the oldest asked");
        assert_eq!(kept.len(), 2);
        kept.asked(3, 3);
        kept.asked(4, 3);
        kept.asked(5, 3);
        assert_eq!(
            kept.over(3),
            (vec![0, 2], true),
            "3, 4 and 5 are this execute's"
        );
        assert_eq!(kept.over(4), (vec![3], false));
    }

    #[test]
    fn mib_switches_read_0_as_their_default() {
        assert_eq!(mib_bound(0, 128), 128 << 20);
        assert_eq!(mib_bound(3, 128), 3 << 20);
    }

    #[test]
    fn code_past_the_bound_is_spilled_and_read_back() {
        let mut store = CodeStore::new(8);
        store.insert("a", Arc::from(&[1u8, 2, 3, 4, 5][..]));
        store.insert("b", Arc::from(&[6u8, 7, 8, 9][..]));
        let counts = store.counts();
        assert_eq!((counts.entries, counts.bytes, counts.spilled), (1, 4, 5));
        assert_eq!(&*store.get(&"a").unwrap().unwrap(), [1, 2, 3, 4, 5]);
        let counts = store.counts();
        assert_eq!(counts.reread, 1);
        assert_eq!((counts.entries, counts.bytes), (1, 5), "b spilled for a");
        assert_eq!(counts.spilled, 9);
        assert_eq!(&*store.get(&"b").unwrap().unwrap(), [6, 7, 8, 9]);
        assert_eq!(&*store.get(&"a").unwrap().unwrap(), [1, 2, 3, 4, 5]);
        assert_eq!(store.counts().spilled, 9, "a blob is written once");
        assert!(store.get(&"c").is_none());
    }

    #[test]
    fn the_spill_file_goes_with_the_store() {
        let mut store = CodeStore::new(0);
        store.insert(1, Arc::from(&[1u8][..]));
        store.insert(2, Arc::from(&[2u8][..]));
        let Spill::Open(_, path, _) = &store.file else {
            panic!("spilled");
        };
        let path = path.clone();
        assert!(path.exists());
        drop(store);
        assert!(!path.exists());
    }

    #[test]
    fn a_used_blob_is_the_newest() {
        let mut store = CodeStore::new(10);
        store.insert(1, Arc::from(&[0u8; 4][..]));
        store.insert(2, Arc::from(&[0u8; 4][..]));
        store.get(&1);
        store.insert(3, Arc::from(&[0u8; 4][..]));
        assert!(store.held.contains_key(&1) && !store.held.contains_key(&2));
    }
}
