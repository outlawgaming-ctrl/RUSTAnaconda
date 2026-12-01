//! The TLS directory: the per-thread data template and the callbacks run
//! before the entry point and at thread start and exit.

use crate::pe::{dir, Executable};
use crate::LoadError;

const WHAT: &str = "TLS directory";
const CALLBACK_SIZE: usize = 8;
/// More callbacks than this is a corrupt table.
const MAX_CALLBACKS: usize = 1024;

/// The TLS directory, with addresses turned into RVAs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tls {
    /// RVA range of the initial data copied into each thread's block.
    pub template: std::ops::Range<u32>,
    /// Bytes of zeros after the template.
    pub zero_fill: u32,
    /// RVA of the slot the loader writes the module's TLS index into.
    pub index_rva: u32,
    /// RVAs of the callback functions, in order.
    pub callbacks: Vec<u32>,
}

pub(crate) fn read(exe: &Executable) -> Result<Option<Tls>, LoadError> {
    let Some(d) = exe.directory(dir::TLS) else {
        return Ok(None);
    };
    let b = exe.bytes();
    let at = exe.at_rva(d.rva, WHAT)?;
    let start = va_to_rva(exe, b.u64(at, WHAT)?)?;
    let end = va_to_rva(exe, b.u64(at + 8, WHAT)?)?;
    if end < start {
        return Err(LoadError::Malformed {
            what: WHAT,
            detail: format!("template ends ({end:#x}) before it starts ({start:#x})"),
        });
    }
    let index_rva = va_to_rva(exe, b.u64(at + 16, WHAT)?)?;
    let callbacks_va = b.u64(at + 24, WHAT)?;
    let zero_fill = b.u32(at + 32, WHAT)?;
    let mut callbacks = Vec::new();
    if callbacks_va != 0 {
        let list = exe.at_rva(va_to_rva(exe, callbacks_va)?, WHAT)?;
        for i in 0.. {
            if i == MAX_CALLBACKS {
                return Err(LoadError::Malformed {
                    what: WHAT,
                    detail: format!("more than {MAX_CALLBACKS} callbacks"),
                });
            }
            let va = b.u64(list + i * CALLBACK_SIZE, WHAT)?;
            if va == 0 {
                break;
            }
            callbacks.push(va_to_rva(exe, va)?);
        }
    }
    Ok(Some(Tls {
        template: start..end,
        zero_fill,
        index_rva,
        callbacks,
    }))
}

/// An address at the preferred base, as an RVA inside the image.
fn va_to_rva(exe: &Executable, va: u64) -> Result<u32, LoadError> {
    va.checked_sub(exe.image_base)
        .filter(|&rva| rva < exe.size_of_image as u64)
        .map(|rva| rva as u32)
        .ok_or(LoadError::Malformed {
            what: WHAT,
            detail: format!("address {va:#x} is outside the image"),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testpe::TestPe;

    #[test]
    fn reads_template_index_and_callbacks() {
        let file = TestPe::new().with_tls().build();
        let exe = Executable::parse(&file).unwrap();
        let tls = exe.tls.unwrap();
        assert_eq!(
            tls.template,
            TestPe::DATA_RVA + 0x100..TestPe::DATA_RVA + 0x110
        );
        assert_eq!(tls.index_rva, TestPe::DATA_RVA + 0x120);
        assert_eq!(tls.zero_fill, 0x20);
        assert_eq!(tls.callbacks, [TestPe::TEXT_RVA + 0x10]);
    }

    #[test]
    fn absent_without_directory() {
        let file = TestPe::new().build();
        assert_eq!(Executable::parse(&file).unwrap().tls, None);
    }
}
