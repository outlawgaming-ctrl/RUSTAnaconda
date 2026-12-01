//! Bounds-checked little-endian reads. Every read of the executable goes
//! through here, so a truncated or hostile file is an error, never a panic.

use crate::LoadError;

/// A byte slice read with offsets checked against its length.
#[derive(Clone, Copy)]
pub(crate) struct Bytes<'a>(pub &'a [u8]);

impl<'a> Bytes<'a> {
    pub fn slice(
        &self,
        offset: usize,
        len: usize,
        what: &'static str,
    ) -> Result<&'a [u8], LoadError> {
        offset
            .checked_add(len)
            .and_then(|end| self.0.get(offset..end))
            .ok_or(LoadError::Truncated { what, offset })
    }

    pub fn u16(&self, offset: usize, what: &'static str) -> Result<u16, LoadError> {
        Ok(u16::from_le_bytes(
            self.slice(offset, 2, what)?.try_into().unwrap(),
        ))
    }

    pub fn u32(&self, offset: usize, what: &'static str) -> Result<u32, LoadError> {
        Ok(u32::from_le_bytes(
            self.slice(offset, 4, what)?.try_into().unwrap(),
        ))
    }

    pub fn u64(&self, offset: usize, what: &'static str) -> Result<u64, LoadError> {
        Ok(u64::from_le_bytes(
            self.slice(offset, 8, what)?.try_into().unwrap(),
        ))
    }

    /// A NUL-terminated ASCII string of at most `max` bytes.
    pub fn c_str(
        &self,
        offset: usize,
        max: usize,
        what: &'static str,
    ) -> Result<String, LoadError> {
        let tail = self
            .0
            .get(offset..)
            .ok_or(LoadError::Truncated { what, offset })?;
        let tail = &tail[..tail.len().min(max)];
        let end = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or(LoadError::Malformed {
                what,
                detail: format!("no terminator within {max} bytes at {offset:#x}"),
            })?;
        let s = &tail[..end];
        if !s.is_ascii() {
            return Err(LoadError::Malformed {
                what,
                detail: format!("non-ASCII name at {offset:#x}"),
            });
        }
        Ok(String::from_utf8(s.to_vec()).unwrap())
    }
}
