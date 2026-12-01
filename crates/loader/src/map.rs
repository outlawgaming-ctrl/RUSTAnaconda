//! Laying the executable out in memory, as the console's loader would.

use crate::pe::Executable;
use crate::LoadError;

/// The executable laid out at `base`: headers and sections at their RVAs,
/// uninitialised space zeroed, relocations applied for `base`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub base: u64,
    pub bytes: Vec<u8>,
}

impl Image {
    /// The 8 bytes at `rva`, little-endian.
    pub fn u64_at(&self, rva: u32) -> Option<u64> {
        let at = rva as usize;
        Some(u64::from_le_bytes(
            self.bytes.get(at..at + 8)?.try_into().ok()?,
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
        let mut bytes = vec![0u8; self.size_of_image as usize];
        let headers = (self.size_of_headers as usize)
            .min(self.file.len())
            .min(bytes.len());
        bytes[..headers].copy_from_slice(&self.file[..headers]);
        for s in &self.sections {
            // Raw data past the virtual size is file padding, not image.
            let len = s.raw_size.min(s.memory_size()) as usize;
            let src = self
                .bytes()
                .slice(s.raw_offset as usize, len, "section data")?;
            let dst = s.virtual_address as usize;
            bytes[dst..dst + len].copy_from_slice(src);
        }
        let delta = base.wrapping_sub(self.image_base);
        for &rva in &self.relocations {
            let at = rva as usize;
            let slot = bytes.get_mut(at..at + 8).ok_or(LoadError::Malformed {
                what: "relocation table",
                detail: format!("fix-up at {rva:#x} is outside the image"),
            })?;
            let value = u64::from_le_bytes((&*slot).try_into().unwrap()).wrapping_add(delta);
            slot.copy_from_slice(&value.to_le_bytes());
        }
        Ok(Image { base, bytes })
    }
}

#[cfg(test)]
mod tests {
    use crate::pe::Executable;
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
        // Code is copied, and the rest of the image is zero.
        assert_eq!(moved.bytes[TestPe::TEXT_RVA as usize], TestPe::CODE[0]);
        assert_eq!(moved.u64_at(TestPe::DATA_RVA + 16), Some(0));
    }

    #[test]
    fn moving_without_relocations_is_refused() {
        let file = TestPe::new().without_relocations().build();
        let exe = Executable::parse(&file).unwrap();
        assert!(exe.map(TestPe::IMAGE_BASE).is_ok());
        assert!(exe.map(TestPe::IMAGE_BASE + 0x10000).is_err());
    }
}
