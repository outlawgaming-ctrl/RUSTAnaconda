//! Bounds-checked little-endian reads of the file. Every file-offset read
//! goes through here, so a truncated or hostile file is an error, never a
//! panic.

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
            .ok_or(LoadError::Truncated { what, offset, len })
    }

    pub fn u16(&self, offset: usize, what: &'static str) -> Result<u16, LoadError> {
        Ok(u16::from_le_bytes(self.array(offset, what)?))
    }

    pub fn u32(&self, offset: usize, what: &'static str) -> Result<u32, LoadError> {
        Ok(u32::from_le_bytes(self.array(offset, what)?))
    }

    pub fn u64(&self, offset: usize, what: &'static str) -> Result<u64, LoadError> {
        Ok(u64::from_le_bytes(self.array(offset, what)?))
    }

    fn array<const N: usize>(
        &self,
        offset: usize,
        what: &'static str,
    ) -> Result<[u8; N], LoadError> {
        Ok(self
            .slice(offset, N, what)?
            .try_into()
            .expect("slice has length N"))
    }
}
