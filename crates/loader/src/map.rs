//! Laying the executable out in memory, as the console's loader would.

use crate::pe::{malformed, Executable, MAX_SIZE_OF_IMAGE};
use crate::reloc::DIR64_SIZE;
use crate::LoadError;

/// The executable laid out at `base`: headers and sections at their RVAs,
/// uninitialised space zeroed, relocations applied for `base`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// The address the image was laid out for.
    pub base: u64,
    /// The image's memory, `size_of_image` bytes from `base`.
    pub bytes: Vec<u8>,
}

impl Image {
    /// The 8 bytes at `rva`, little-endian.
    pub fn u64_at(&self, rva: u32) -> Option<u64> {
        let at = rva as usize;
        Some(u64::from_le_bytes(
            self.bytes.get(at..at + DIR64_SIZE)?.try_into().ok()?,
        ))
    }
}

impl Executable<'_> {
    /// Lays the image out at `base` and applies its relocations.
    ///
    /// An image without relocations can only go at its preferred base.
    pub fn map(&self, base: u64) -> Result<Image, LoadError> {
        const WHAT: &str = "image layout";
        if base != self.image_base && self.relocations.is_empty() {
            return Err(LoadError::Unsupported {
                what: WHAT,
                detail: format!(
                    "no relocations, so it cannot move from {:#x} to {base:#x}",
                    self.image_base
                ),
            });
        }
        // The fields are public, so a caller may have changed them since
        // parse(): every copy is bounds-checked and errors instead of panicking.
        if self.size_of_image > MAX_SIZE_OF_IMAGE {
            return Err(malformed(
                WHAT,
                format!(
                    "image size {:#x} is over the {MAX_SIZE_OF_IMAGE:#x} cap",
                    self.size_of_image
                ),
            ));
        }
        let mut bytes = vec![0u8; self.size_of_image as usize];
        let headers = (self.size_of_headers as usize)
            .min(self.file.len())
            .min(bytes.len());
        bytes[..headers].copy_from_slice(&self.file[..headers]);
        for s in &self.sections {
            let len = s.file_backed_size() as usize;
            if len == 0 {
                // No file data (a .bss-style section): its raw offset means nothing.
                continue;
            }
            let src = span(self.file, s.raw_offset, len).ok_or_else(|| {
                malformed(WHAT, format!("{} raw data is outside the file", s.name))
            })?;
            let dst = span_mut(&mut bytes, s.virtual_address, len)
                .ok_or_else(|| malformed(WHAT, format!("{} runs past the image", s.name)))?;
            dst.copy_from_slice(src);
        }
        let delta = base.wrapping_sub(self.image_base);
        for &rva in &self.relocations {
            let slot = span_mut(&mut bytes, rva, DIR64_SIZE).ok_or_else(|| {
                malformed(WHAT, format!("fix-up at {rva:#x} runs past the image"))
            })?;
            let value =
                u64::from_le_bytes((&*slot).try_into().expect("8 bytes")).wrapping_add(delta);
            slot.copy_from_slice(&value.to_le_bytes());
        }
        Ok(Image { base, bytes })
    }
}

/// `len` bytes of `bytes` from `at`, or `None` when they run past the end.
fn span(bytes: &[u8], at: u32, len: usize) -> Option<&[u8]> {
    bytes.get(at as usize..)?.get(..len)
}

/// Mutable [`span`].
fn span_mut(bytes: &mut [u8], at: u32, len: usize) -> Option<&mut [u8]> {
    bytes.get_mut(at as usize..)?.get_mut(..len)
}

#[cfg(test)]
mod tests {
    use crate::pe::{Executable, MAX_SIZE_OF_IMAGE};
    use crate::testpe::TestPe;

    #[test]
    fn maps_sections_and_applies_relocations() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        let at_base = exe.map(TestPe::IMAGE_BASE).unwrap();
        assert_eq!(at_base.bytes.len(), exe.size_of_image as usize);
        assert_eq!(
            at_base.u64_at(TestPe::DATA_RVA),
            Some(TestPe::IMAGE_BASE + TestPe::TEXT_RVA as u64)
        );

        const NEW_BASE: u64 = 0x7ff0_0000_0000;
        let moved = exe.map(NEW_BASE).unwrap();
        assert_eq!(
            moved.u64_at(TestPe::DATA_RVA),
            Some(NEW_BASE + TestPe::TEXT_RVA as u64)
        );
        assert_eq!(
            moved.u64_at(TestPe::DATA_RVA + 8),
            Some(NEW_BASE + TestPe::DATA_RVA as u64)
        );
        assert_eq!(moved.bytes[TestPe::TEXT_RVA as usize], TestPe::CODE[0]);
        assert_eq!(moved.u64_at(TestPe::DATA_RVA + 16), Some(0));
    }

    #[test]
    fn map_copies_the_headers() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        let image = exe.map(TestPe::IMAGE_BASE).unwrap();
        let n = exe.size_of_headers as usize;
        assert_eq!(image.bytes[..n], file[..n]);
    }

    #[test]
    fn moving_without_relocations_is_refused() {
        let file = TestPe::new().without_relocations().build();
        let exe = Executable::parse(&file).unwrap();
        assert!(exe.map(TestPe::IMAGE_BASE).is_ok());
        assert!(exe.map(TestPe::IMAGE_BASE + 0x10000).is_err());
    }

    #[test]
    fn edited_fields_give_errors_not_panics() {
        let file = TestPe::new().build();
        let parsed = Executable::parse(&file).unwrap();

        let mut exe = parsed.clone();
        exe.relocations.push(exe.size_of_image - 4);
        assert!(exe
            .map(TestPe::IMAGE_BASE)
            .unwrap_err()
            .to_string()
            .contains("fix-up"));

        let mut exe = parsed.clone();
        exe.sections[0].raw_offset = file.len() as u32;
        assert!(exe
            .map(TestPe::IMAGE_BASE)
            .unwrap_err()
            .to_string()
            .contains("outside the file"));

        let mut exe = parsed.clone();
        exe.sections[0].virtual_address = exe.size_of_image - 4;
        assert!(exe
            .map(TestPe::IMAGE_BASE)
            .unwrap_err()
            .to_string()
            .contains("past the image"));

        let mut exe = parsed.clone();
        exe.size_of_image = MAX_SIZE_OF_IMAGE + 1;
        assert!(exe
            .map(TestPe::IMAGE_BASE)
            .unwrap_err()
            .to_string()
            .contains("cap"));

        let mut exe = parsed;
        exe.size_of_image = 0x10;
        assert!(exe.map(TestPe::IMAGE_BASE).is_err());
    }
}
