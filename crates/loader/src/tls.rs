//! The TLS directory: the per-thread data template and the callbacks run
//! before the entry point and at thread start and exit.

use crate::pe::{dir, Executable};
use crate::LoadError;

const WHAT: &str = "TLS directory";

/// Field offsets of IMAGE_TLS_DIRECTORY64.
pub(crate) mod field {
    pub const START: u32 = 0;
    pub const END: u32 = 8;
    pub const INDEX: u32 = 16;
    pub const CALLBACKS: u32 = 24;
    pub const ZERO_FILL: u32 = 32;
}

const CALLBACK_SIZE: u32 = 8;
/// More callbacks than this is a corrupt table.
pub(crate) const MAX_CALLBACKS: u32 = 1024;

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
    let at = |off: u32| {
        d.rva
            .checked_add(off)
            .ok_or_else(|| malformed(format!("directory at {:#x} overflows", d.rva)))
    };
    let start = va_to_rva(exe, exe.u64_at_rva(at(field::START)?, WHAT)?)?;
    let end = va_to_rva(exe, exe.u64_at_rva(at(field::END)?, WHAT)?)?;
    if end < start {
        return Err(malformed(format!(
            "template ends ({end:#x}) before it starts ({start:#x})"
        )));
    }
    let index_rva = va_to_rva(exe, exe.u64_at_rva(at(field::INDEX)?, WHAT)?)?;
    let callbacks_va = exe.u64_at_rva(at(field::CALLBACKS)?, WHAT)?;
    let zero_fill = exe.u32_at_rva(at(field::ZERO_FILL)?, WHAT)?;
    let callbacks = if callbacks_va == 0 {
        Vec::new()
    } else {
        read_callbacks(exe, va_to_rva(exe, callbacks_va)?)?
    };
    Ok(Some(Tls {
        template: start..end,
        zero_fill,
        index_rva,
        callbacks,
    }))
}

/// The zero-terminated list of callback addresses at `list`, as RVAs.
fn read_callbacks(exe: &Executable, list: u32) -> Result<Vec<u32>, LoadError> {
    let mut callbacks = Vec::new();
    for i in 0..MAX_CALLBACKS {
        let rva = list
            .checked_add(i * CALLBACK_SIZE)
            .ok_or_else(|| malformed(format!("callback list at {list:#x} overflows")))?;
        let va = exe.u64_at_rva(rva, WHAT)?;
        if va == 0 {
            return Ok(callbacks);
        }
        callbacks.push(va_to_rva(exe, va)?);
    }
    Err(malformed(format!("more than {MAX_CALLBACKS} callbacks")))
}

/// An address at the preferred base, as an RVA inside the image.
fn va_to_rva(exe: &Executable, va: u64) -> Result<u32, LoadError> {
    va.checked_sub(exe.image_base)
        .filter(|&rva| rva < exe.size_of_image as u64)
        .map(|rva| rva as u32)
        .ok_or_else(|| malformed(format!("address {va:#x} is outside the image")))
}

fn malformed(detail: String) -> LoadError {
    LoadError::Malformed { what: WHAT, detail }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testpe::{self, put64, TestPe};

    fn tls_file(patch: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut f = TestPe::new().with_tls().build();
        patch(&mut f);
        f
    }

    fn tls_field(off: u32) -> usize {
        testpe::rdata_file(testpe::TLS_DIRECTORY) + off as usize
    }

    #[test]
    fn reads_template_index_and_callbacks() {
        let file = TestPe::new().with_tls().build();
        let tls = Executable::parse(&file).unwrap().tls.unwrap();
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

    #[test]
    fn no_callback_list_means_no_callbacks() {
        let f = tls_file(|f| put64(f, tls_field(field::CALLBACKS), 0));
        assert!(Executable::parse(&f)
            .unwrap()
            .tls
            .unwrap()
            .callbacks
            .is_empty());
    }

    #[test]
    fn addresses_outside_the_image_are_refused() {
        let below = TestPe::IMAGE_BASE - 8;
        let past = TestPe::IMAGE_BASE + TestPe::SIZE_OF_IMAGE as u64;
        for (off, va) in [
            (field::START, below),
            (field::INDEX, past),
            (field::CALLBACKS, past),
        ] {
            let f = tls_file(|f| put64(f, tls_field(off), va));
            let e = Executable::parse(&f).unwrap_err();
            assert!(e.to_string().contains("outside the image"), "{off}: {e}");
        }
    }

    #[test]
    fn inverted_template_is_refused() {
        let f = tls_file(|f| {
            put64(
                f,
                tls_field(field::END),
                TestPe::IMAGE_BASE + TestPe::DATA_RVA as u64,
            )
        });
        assert!(Executable::parse(&f)
            .unwrap_err()
            .to_string()
            .contains("before it starts"));
    }

    #[test]
    fn unterminated_callback_list_is_refused() {
        // A list of callbacks filling .rdata to its end with no terminator.
        let f = tls_file(|f| {
            let list = testpe::TLS_CALLBACKS;
            let callback = TestPe::IMAGE_BASE + TestPe::TEXT_RVA as u64;
            for off in (list..testpe::RDATA_SIZE).step_by(CALLBACK_SIZE as usize) {
                put64(f, testpe::rdata_file(off), callback);
            }
        });
        // The walk runs off the end of .rdata rather than finding a 0.
        let e = Executable::parse(&f).unwrap_err();
        assert!(matches!(e, LoadError::Malformed { what: WHAT, .. }), "{e}");
    }
}
