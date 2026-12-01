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
    /// Lays the image out at `base` in a new buffer and applies its
    /// relocations. A wrapper around [`Self::map_into`], so there is one
    /// layout path.
    pub fn map(&self, base: u64) -> Result<Image, LoadError> {
        let len = self.check_mappable(base)?;
        let mut bytes = vec![0u8; len];
        self.map_into(&mut bytes, base)?;
        Ok(Image { base, bytes })
    }

    /// Lays the image out in `dst`, which the caller places at `base`:
    /// copies the headers and each section's file data to their RVAs and
    /// applies the relocations for `base`.
    ///
    /// `dst` must be exactly `size_of_image` bytes and already zeroed (a new
    /// buffer or a fresh OS reservation). Bytes the file does not back are
    /// left untouched, so pages that are all zero fill (a large `.bss`) are
    /// never written and never join the working set (rule 19).
    ///
    /// An image without relocations can only go at its preferred base.
    pub fn map_into(&self, dst: &mut [u8], base: u64) -> Result<(), LoadError> {
        let len = self.check_mappable(base)?;
        if dst.len() != len {
            return Err(malformed(
                LAYOUT,
                format!(
                    "destination is {:#x} bytes, the image needs {len:#x}",
                    dst.len()
                ),
            ));
        }
        let headers = (self.size_of_headers as usize)
            .min(self.file.len())
            .min(dst.len());
        dst[..headers].copy_from_slice(&self.file[..headers]);
        for s in &self.sections {
            let len = s.file_backed_size() as usize;
            if len == 0 {
                // No file data (a .bss-style section): its raw offset means nothing.
                continue;
            }
            let src = span(self.file, s.raw_offset, len).ok_or_else(|| {
                malformed(LAYOUT, format!("{} raw data is outside the file", s.name))
            })?;
            let to = span_mut(dst, s.virtual_address, len)
                .ok_or_else(|| malformed(LAYOUT, format!("{} runs past the image", s.name)))?;
            to.copy_from_slice(src);
        }
        let delta = base.wrapping_sub(self.image_base);
        for &rva in &self.relocations {
            let slot = span_mut(dst, rva, DIR64_SIZE).ok_or_else(|| {
                malformed(LAYOUT, format!("fix-up at {rva:#x} runs past the image"))
            })?;
            let value =
                u64::from_le_bytes((&*slot).try_into().expect("8 bytes")).wrapping_add(delta);
            slot.copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }

    /// The image's size in bytes, checked that it can be laid out at `base`.
    fn check_mappable(&self, base: u64) -> Result<usize, LoadError> {
        if base != self.image_base && self.relocations.is_empty() {
            return Err(LoadError::Unsupported {
                what: LAYOUT,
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
                LAYOUT,
                format!(
                    "image size {:#x} is over the {MAX_SIZE_OF_IMAGE:#x} cap",
                    self.size_of_image
                ),
            ));
        }
        Ok(self.size_of_image as usize)
    }
}

/// The `what` of every layout error.
const LAYOUT: &str = "image layout";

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
    fn map_into_gives_the_same_bytes_as_map() {
        let file = TestPe::new().with_imports().with_tls().build();
        let exe = Executable::parse(&file).unwrap();
        const NEW_BASE: u64 = 0x7ff0_0000_0000;
        for base in [TestPe::IMAGE_BASE, NEW_BASE] {
            let mut dst = vec![0u8; exe.size_of_image as usize];
            exe.map_into(&mut dst, base).unwrap();
            assert_eq!(dst, exe.map(base).unwrap().bytes);
        }
    }

    #[test]
    fn map_into_needs_a_destination_of_the_image_size() {
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        for len in [
            exe.size_of_image as usize - 1,
            exe.size_of_image as usize + 1,
        ] {
            let mut dst = vec![0u8; len];
            let e = exe.map_into(&mut dst, TestPe::IMAGE_BASE).unwrap_err();
            assert!(e.to_string().contains("destination"), "{e}");
        }
    }

    #[test]
    fn map_into_leaves_zero_fill_untouched() {
        // Bytes the file does not back are never written, so a fresh
        // reservation's untouched pages stay untouched.
        const MARK: u8 = 0xee;
        let file = TestPe::new().build();
        let exe = Executable::parse(&file).unwrap();
        let mut dst = vec![MARK; exe.size_of_image as usize];
        exe.map_into(&mut dst, TestPe::IMAGE_BASE).unwrap();
        let past_headers = exe.size_of_headers as usize;
        assert_eq!(dst[past_headers], MARK);
        assert_eq!(dst[exe.size_of_image as usize - 1], MARK);
    }

    #[test]
    fn with_code_puts_the_code_at_the_start_of_text() {
        const CODE: [u8; 3] = [0x90, 0x90, 0xc3]; // nop; nop; ret
        let file = TestPe::new().with_code(&CODE).build();
        let image = Executable::parse(&file)
            .unwrap()
            .map(TestPe::IMAGE_BASE)
            .unwrap();
        let text = TestPe::TEXT_RVA as usize;
        assert_eq!(image.bytes[text..text + CODE.len()], CODE);
    }

    #[test]
    #[should_panic(expected = "do not fit")]
    fn with_code_refuses_code_larger_than_text() {
        let _ = TestPe::new().with_code(&[0xcc; TestPe::MAX_CODE + 1]);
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
