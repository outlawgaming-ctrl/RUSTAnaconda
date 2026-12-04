//! The player's texture stores, read only.
//!
//! The layout is the one bcpack-rs's texture store reader uses (MIT OR
//! Apache-2.0, see `CREDITS.md`), described rather than ported, with one
//! correction measured on the player's stores: the chunk table starts at
//! 0x10, so its first entry is the store's own index region and its last is
//! an end marker at the file size and the virtual size. All little-endian.
//!
//! | offset | field |
//! |---|---|
//! | 0x00 | magic `RDS5` |
//! | 0x04 | u32: entries in the chunk table |
//! | 0x08 | u32, then the low byte of the next u32: the virtual size (40 bits) |
//! | 0x10 | the chunk table: (u32 `a`, u32 `b`) per entry |
//!
//! An entry's `a` bits 0-25 are its file offset / 256 and bits 26-29 its
//! codec (`(a >> 24) & 0x3C`: 0 stored, 0x20 zlib, else a BCPack mode, see
//! [`Mode::from_codec`]); `a` bits 30-31 and `b` bits 0-19 its virtual
//! start / 4096; `b` bits 20-31 the zero bytes padding its stored data.
//! Chunk `i` runs from entry `i` to entry `i + 1` in both spaces.

use anaconda_bcpack::format::Mode;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// What a store file starts with.
pub const MAGIC: &[u8; 4] = b"RDS5";
/// Where the chunk table starts.
const TABLE: usize = 0x10;
/// Bytes of one chunk-table entry.
const ENTRY: usize = 8;
/// File offsets are stored in units of this many bytes.
const OFFSET_UNIT: u64 = 256;
/// Virtual starts are stored in pages of this many bytes.
pub const PAGE: u64 = 4096;
/// Codec values that are not BCPack.
const STORED: u8 = 0x00;
const ZLIB: u8 = 0x20;

/// How a chunk's data is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Stored,
    Zlib,
    Packed(Mode),
    Unknown(u8),
}

impl Codec {
    fn of(code: u8) -> Codec {
        match code {
            STORED => Codec::Stored,
            ZLIB => Codec::Zlib,
            c => Mode::from_codec(c).map_or(Codec::Unknown(c), Codec::Packed),
        }
    }
}

/// One chunk of a store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub codec: Codec,
    /// File offset and length of the stored data, padding included.
    pub offset: u64,
    pub stored: u64,
    pub pad: u64,
    /// Where the chunk's unpacked bytes sit in the store's virtual space.
    pub vstart: u64,
    pub vlen: u64,
}

/// A store's chunks (its index region left out), parsed from the bytes
/// from the start of the file through the chunk table.
pub fn parse(head: &[u8], file_len: u64) -> Result<Vec<Chunk>, String> {
    let u32_at = |at: usize| -> Result<u32, String> {
        head.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .ok_or_else(|| format!("header cut at {at:#x}"))
    };
    if head.get(..4) != Some(MAGIC) {
        return Err("not a texture store (no RDS5 magic)".into());
    }
    let entries = u32_at(4)? as usize;
    if entries < 2 {
        return Err(format!("{entries} chunk-table entries, need at least 2"));
    }
    let virtual_size = u32_at(8)? as u64 | ((u32_at(12)? & 0xFF) as u64) << 32;
    let mut table = Vec::with_capacity(entries);
    for k in 0..entries {
        let (a, b) = (u32_at(TABLE + ENTRY * k)?, u32_at(TABLE + ENTRY * k + 4)?);
        let offset = (a & 0x03FF_FFFF) as u64 * OFFSET_UNIT;
        let vpage = (a >> 30) as u64 | ((b & 0xF_FFFF) as u64) << 2;
        table.push((
            offset,
            vpage * PAGE,
            (b >> 20) as u64,
            Codec::of(((a >> 24) & 0x3C) as u8),
        ));
    }
    let end = table[entries - 1];
    if (end.0, end.1) != (file_len, virtual_size) {
        return Err(format!(
            "end marker at file {:#x}, virtual {:#x}; the file is {file_len:#x} and the header's virtual size {virtual_size:#x}",
            end.0, end.1
        ));
    }
    let mut chunks = Vec::with_capacity(entries - 2);
    for (k, w) in table.windows(2).enumerate().skip(1) {
        let ((offset, vstart, pad, codec), (next_offset, next_vstart, _, _)) = (w[0], w[1]);
        let stored = next_offset
            .checked_sub(offset)
            .filter(|&s| s >= pad)
            .ok_or_else(|| format!("chunk {k}: file offsets go backwards or padding exceeds it"))?;
        let vlen = next_vstart
            .checked_sub(vstart)
            .ok_or_else(|| format!("chunk {k}: virtual starts go backwards"))?;
        chunks.push(Chunk {
            codec,
            offset,
            stored,
            pad,
            vstart,
            vlen,
        });
    }
    Ok(chunks)
}

/// One open store.
pub struct Store {
    pub path: PathBuf,
    pub chunks: Vec<Chunk>,
    file: File,
}

impl Store {
    /// Opens a store and reads its chunk table.
    pub fn open(path: &Path) -> Result<Store, String> {
        let at = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut file = File::open(path).map_err(at)?;
        let file_len = file.metadata().map_err(at)?.len();
        let mut head = vec![0u8; TABLE];
        file.read_exact(&mut head).map_err(at)?;
        let entries = u32::from_le_bytes(head[4..8].try_into().unwrap()) as u64;
        let table_end = TABLE as u64 + ENTRY as u64 * entries;
        if table_end > file_len {
            return Err(format!(
                "{}: chunk table runs past the file",
                path.display()
            ));
        }
        head.resize(table_end as usize, 0);
        file.read_exact(&mut head[TABLE..]).map_err(at)?;
        let chunks = parse(&head, file_len).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Store {
            path: path.to_path_buf(),
            chunks,
            file,
        })
    }

    /// The stored bytes of chunk `k`, padding included (as BCPack decodes them).
    pub fn stored(&self, k: usize) -> Result<Vec<u8>, String> {
        let c = &self.chunks[k];
        let mut buf = vec![0u8; c.stored as usize];
        let mut f = &self.file;
        f.seek(SeekFrom::Start(c.offset))
            .and_then(|_| f.read_exact(&mut buf))
            .map_err(|e| format!("{} chunk {k}: {e}", self.path.display()))?;
        Ok(buf)
    }

    /// The unpacked bytes of plain chunk `k` (stored or zlib), or None for
    /// a BCPack or unknown chunk.
    pub fn plain(&self, k: usize) -> Result<Option<Vec<u8>>, String> {
        let c = self.chunks[k];
        let what = || format!("{} chunk {k}", self.path.display());
        let len = c.vlen as usize;
        match c.codec {
            Codec::Stored => {
                let mut data = self.stored(k)?;
                if data.len() < len {
                    return Err(format!(
                        "{}: stored data shorter than its virtual size",
                        what()
                    ));
                }
                data.truncate(len);
                Ok(Some(data))
            }
            Codec::Zlib => {
                let data = self.stored(k)?;
                let out = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&data, len)
                    .map_err(|e| format!("{}: zlib: {e:?}", what()))?;
                if out.len() != len {
                    return Err(format!(
                        "{}: zlib gave {} of {len} bytes",
                        what(),
                        out.len()
                    ));
                }
                Ok(Some(out))
            }
            Codec::Packed(_) | Codec::Unknown(_) => Ok(None),
        }
    }

    /// The store's virtual bytes `start..start + len`, or None when the
    /// range is not all in plain chunks.
    pub fn read_virtual(&self, start: u64, len: u64) -> Result<Option<Vec<u8>>, String> {
        let end = start + len;
        let first = self.chunks.partition_point(|c| c.vstart + c.vlen <= start);
        let mut out = Vec::with_capacity(len as usize);
        for (k, c) in self.chunks.iter().enumerate().skip(first) {
            if c.vstart >= end || out.len() as u64 == len {
                break;
            }
            if c.vstart > start + out.len() as u64 {
                return Ok(None);
            }
            let Some(data) = self.plain(k)? else {
                return Ok(None);
            };
            let from = (start + out.len() as u64 - c.vstart) as usize;
            let to = ((end - c.vstart) as usize).min(data.len());
            out.extend_from_slice(&data[from..to]);
        }
        Ok((out.len() as u64 == len).then_some(out))
    }
}

/// Every store under `root` (itself, if it is a file), found by its magic,
/// in path order.
pub fn store_files(root: &Path) -> Result<Vec<PathBuf>, String> {
    if !root.exists() {
        return Err(format!("{}: not found", root.display()));
    }
    let mut files = Vec::new();
    walk(root, &mut files).map_err(|e| format!("{}: {e}", root.display()))?;
    if files.is_empty() {
        return Err(format!("{}: holds no texture store", root.display()));
    }
    files.sort();
    Ok(files)
}

fn walk(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if path.is_dir() {
        for entry in std::fs::read_dir(path)? {
            walk(&entry?.path(), out)?;
        }
    } else {
        let mut magic = [0u8; 4];
        let is_store = File::open(path)
            .and_then(|mut f| f.read_exact(&mut magic))
            .is_ok_and(|_| &magic == MAGIC);
        if is_store {
            out.push(path.to_path_buf());
        }
    }
    Ok(())
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// One entry's two words.
    fn entry(offset: u64, vstart: u64, pad: u64, codec: u8) -> [u32; 2] {
        let vpage = vstart / PAGE;
        let a = (offset / OFFSET_UNIT) as u32 | (codec as u32) << 24 | ((vpage & 3) as u32) << 30;
        let b = (vpage >> 2) as u32 | (pad as u32) << 20;
        [a, b]
    }

    /// A store's bytes: an index region, then `chunks` as (codec, stored
    /// bytes, pad, virtual length), each at a 256-byte offset.
    pub fn build(chunks: &[(u8, Vec<u8>, u64, u64)]) -> Vec<u8> {
        let entries = chunks.len() + 2;
        let table_end = TABLE + ENTRY * entries;
        let mut data = vec![0u8; table_end.next_multiple_of(OFFSET_UNIT as usize)];
        let mut words = vec![entry(0, 0, 0, STORED)];
        let mut vstart = PAGE;
        for (codec, bytes, pad, vlen) in chunks {
            words.push(entry(data.len() as u64, vstart, *pad, *codec));
            data.extend_from_slice(bytes);
            data.resize(data.len().next_multiple_of(OFFSET_UNIT as usize), 0);
            vstart += vlen;
        }
        words.push(entry(data.len() as u64, vstart, 0, 0));
        data[..4].copy_from_slice(MAGIC);
        data[4..8].copy_from_slice(&(entries as u32).to_le_bytes());
        data[8..12].copy_from_slice(&(vstart as u32).to_le_bytes());
        data[12] = (vstart >> 32) as u8;
        for (k, w) in words.iter().enumerate() {
            data[TABLE + ENTRY * k..][..4].copy_from_slice(&w[0].to_le_bytes());
            data[TABLE + ENTRY * k + 4..][..4].copy_from_slice(&w[1].to_le_bytes());
        }
        data
    }

    /// A fresh scratch folder for one test.
    pub fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bcpack-fit-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn chunks_are_read_back() {
        let plain: Vec<u8> = (0..PAGE as usize).map(|i| (i * 7) as u8).collect();
        let zlib = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let store = build(&[
            (STORED, plain.clone(), 0, PAGE),
            (ZLIB, zlib.clone(), 0, PAGE),
            (0x14, vec![1, 2, 3, 0, 0], 2, 2 * PAGE),
        ]);
        let dir = scratch("read");
        let path = dir.join("a.bin");
        std::fs::write(&path, &store).unwrap();
        std::fs::write(dir.join("not-a-store.bin"), b"RDS4....").unwrap();
        assert_eq!(store_files(&dir).unwrap(), std::slice::from_ref(&path));
        let s = Store::open(&path).unwrap();
        let codecs: Vec<Codec> = s.chunks.iter().map(|c| c.codec).collect();
        assert_eq!(
            codecs,
            [Codec::Stored, Codec::Zlib, Codec::Packed(Mode::Bc5)]
        );
        assert_eq!(s.chunks[2].pad, 2);
        assert_eq!(s.chunks[2].vlen, 2 * PAGE);
        assert_eq!(s.plain(0).unwrap().unwrap(), plain);
        assert_eq!(s.plain(1).unwrap().unwrap(), plain);
        assert_eq!(s.plain(2).unwrap(), None);
        assert_eq!(&s.stored(2).unwrap()[..5], &[1, 2, 3, 0, 0]);
        // Virtual bytes across the two plain chunks, and not into BCPack.
        let both = s.read_virtual(PAGE + 100, PAGE).unwrap().unwrap();
        assert_eq!(&both[..PAGE as usize - 100], &plain[100..]);
        assert_eq!(&both[PAGE as usize - 100..], &plain[..100]);
        assert_eq!(s.read_virtual(2 * PAGE, 2 * PAGE).unwrap(), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_root_without_stores_is_refused() {
        let dir = scratch("empty");
        std::fs::write(dir.join("not-a-store.bin"), b"RDS4....").unwrap();
        assert!(store_files(&dir).unwrap_err().contains("no texture store"));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(store_files(&dir).unwrap_err().contains("not found"));
    }

    #[test]
    fn bad_tables_are_refused() {
        let store = build(&[(STORED, vec![0; 16], 0, PAGE)]);
        let len = store.len() as u64;
        assert!(parse(&store, len).is_ok());
        let err = parse(&store, len + 256).unwrap_err();
        assert!(err.contains("end marker"), "{err}");
        let mut bad = store.clone();
        bad[0] = b'X';
        assert!(parse(&bad, len).unwrap_err().contains("magic"));
        let mut one = store.clone();
        one[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(parse(&one, len).unwrap_err().contains("at least 2"));
        assert!(parse(&store[..TABLE + 4], len).unwrap_err().contains("cut"));
        // Padding larger than the chunk.
        let padded = build(&[(STORED, vec![0; 16], 300, PAGE)]);
        let err = parse(&padded, padded.len() as u64).unwrap_err();
        assert!(err.contains("padding"), "{err}");
    }
}
