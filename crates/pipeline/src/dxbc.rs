//! A DXBC container's part lookup, headless: the one walk of the container
//! format that root signatures ([`crate::root_signature`]) and the shader
//! translator's containers share. Each caller names the part it wants and
//! maps a [`PartError`] to its own error.

use std::fmt;

/// A DXBC container's tag.
pub const DXBC_TAG: [u8; 4] = *b"DXBC";
/// Where a DXBC container keeps its size; the tag, a 16-byte digest and the
/// version come before it.
pub const CONTAINER_SIZE_AT: usize = 24;
/// Where it keeps its part count; the parts' offsets follow.
pub const PART_COUNT_AT: usize = 28;
/// The bytes of a part's tag and size, before its data.
pub const PART_HEADER: usize = 8;

/// The bytes of one little-endian field.
const DWORD: usize = 4;

/// Why a container gives no part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PartError {
    /// `what` needs `len` bytes at byte `at` of the container, which ends
    /// before that (or the offset does not fit in an address).
    Truncated {
        /// The field or part.
        what: &'static str,
        /// Where it starts.
        at: usize,
        /// Its length in bytes.
        len: usize,
    },
    /// No part has the tag asked for.
    Missing,
}

impl fmt::Display for PartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PartError::Truncated { what, at, len } => {
                write!(
                    f,
                    "{what}: needs {len:#x} bytes at offset {at:#x}, past the end"
                )
            }
            PartError::Missing => f.write_str("the container has no such part"),
        }
    }
}

impl std::error::Error for PartError {}

/// The data of the first part tagged `tag` in `container`, read up to the
/// size the container gives; `name` is the part's name in an error. The
/// container's own tag is the caller's to check.
pub fn part<'a>(
    container: &'a [u8],
    tag: [u8; 4],
    name: &'static str,
) -> Result<&'a [u8], PartError> {
    let size = word(container, CONTAINER_SIZE_AT, "container size")?;
    let container = bytes(container, 0, size, "container")?;
    let count = word(container, PART_COUNT_AT, "part count")?;
    for index in 0..count {
        let at = index
            .checked_mul(DWORD)
            .and_then(|offset| offset.checked_add(PART_COUNT_AT + DWORD))
            .ok_or(PartError::Truncated {
                what: "part offset",
                at: PART_COUNT_AT + DWORD,
                len: DWORD,
            })?;
        let offset = word(container, at, "part offset")?;
        let header = bytes(container, offset, PART_HEADER, "part header")?;
        if header[..DWORD] == tag {
            let size = word(header, DWORD, "part header")?;
            let data = offset
                .checked_add(PART_HEADER)
                .ok_or(PartError::Truncated {
                    what: name,
                    at: offset,
                    len: size,
                })?;
            return bytes(container, data, size, name);
        }
    }
    Err(PartError::Missing)
}

/// The `len` bytes of `blob` at `at`.
fn bytes<'a>(
    blob: &'a [u8],
    at: usize,
    len: usize,
    what: &'static str,
) -> Result<&'a [u8], PartError> {
    at.checked_add(len)
        .and_then(|end| blob.get(at..end))
        .ok_or(PartError::Truncated { what, at, len })
}

/// The little-endian dword of `blob` at `at`, as an index; on a target
/// where it does not fit, a value past any blob, which the bounds checks
/// refuse.
fn word(blob: &[u8], at: usize, what: &'static str) -> Result<usize, PartError> {
    let field = bytes(blob, at, DWORD, what)?;
    let value = u32::from_le_bytes(field.try_into().expect("a dword"));
    Ok(usize::try_from(value).unwrap_or(usize::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layout_is_the_documented_one() {
        assert_eq!((CONTAINER_SIZE_AT, PART_COUNT_AT, PART_HEADER), (24, 28, 8));
    }

    #[test]
    fn a_part_is_found_by_its_tag_and_sized_by_the_container() {
        // Tag, digest, version, size, one part offset, then the part.
        let mut blob = DXBC_TAG.to_vec();
        blob.extend([0; 20]);
        blob.extend(0u32.to_le_bytes()); // size, set below
        blob.extend(1u32.to_le_bytes());
        blob.extend(36u32.to_le_bytes());
        blob.extend(*b"ABCD");
        blob.extend(2u32.to_le_bytes());
        blob.extend([7, 8]);
        let size = blob.len() as u32;
        blob[CONTAINER_SIZE_AT..CONTAINER_SIZE_AT + DWORD].copy_from_slice(&size.to_le_bytes());
        assert_eq!(part(&blob, *b"ABCD", "part"), Ok(&[7u8, 8][..]));
        assert_eq!(part(&blob, *b"WXYZ", "part"), Err(PartError::Missing));
        // A size past the container's end cuts the part.
        blob[40..44].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            part(&blob, *b"ABCD", "named"),
            Err(PartError::Truncated {
                what: "named",
                at: 44,
                len: 3
            })
        );
    }
}
