//! The TLS directory: the per-thread data template and the callbacks run
//! before the entry point and at thread start and exit.

use crate::pe::{dir, malformed as malformed_in, Executable};
use crate::LoadError;

const WHAT: &str = "TLS directory";

/// Field offsets of IMAGE_TLS_DIRECTORY64, and its size.
pub(crate) mod field {
    pub const START: u32 = 0;
    pub const END: u32 = 8;
    pub const INDEX: u32 = 16;
    pub const CALLBACKS: u32 = 24;
    pub const ZERO_FILL: u32 = 32;
    pub const DIRECTORY_SIZE: u32 = 40;
}

const CALLBACK_SIZE: u32 = 8;
/// Bytes of the slot the loader writes the TLS index into (a u32).
const INDEX_SIZE: u64 = 4;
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
    /// RVA of the zero-terminated callback list, if there is one.
    pub callback_list: Option<u32>,
}

pub(crate) fn read(exe: &Executable) -> Result<Option<Tls>, LoadError> {
    let Some(d) = exe.directory(dir::TLS) else {
        return Ok(None);
    };
    if d.size < field::DIRECTORY_SIZE {
        return Err(malformed(format!(
            "directory at {:#x} is {:#x} bytes, under the {:#x} it needs",
            d.rva,
            d.size,
            field::DIRECTORY_SIZE
        )));
    }
    // START is at offset 0, so once it is read d.rva is inside the image
    // (under 2^30 bytes) and the later field offsets cannot overflow.
    let at = |off: u32| d.rva + off;
    let start_va = exe.u64_at_rva(at(field::START), WHAT)?;
    let end_va = exe.u64_at_rva(at(field::END), WHAT)?;
    let start = va_to_rva(exe, start_va)?;
    // The end is exclusive: a template may end exactly at the image's end.
    let len = end_va.checked_sub(start_va).ok_or_else(|| {
        malformed(format!(
            "template ends ({end_va:#x}) before it starts ({start_va:#x})"
        ))
    })?;
    exe.check_span(u64::from(start), len, WHAT)?;
    let index_rva = exe.check_span(
        u64::from(va_to_rva(exe, exe.u64_at_rva(at(field::INDEX), WHAT)?)?),
        INDEX_SIZE,
        WHAT,
    )?;
    let callbacks_va = exe.u64_at_rva(at(field::CALLBACKS), WHAT)?;
    let zero_fill = exe.u32_at_rva(at(field::ZERO_FILL), WHAT)?;
    // Each title thread allocates this block, so a corrupt size must not
    // reach it: no real block is larger than the image it comes from.
    if len + u64::from(zero_fill) > u64::from(exe.size_of_image) {
        return Err(malformed(format!(
            "template ({len:#x} bytes) and zero fill ({zero_fill:#x}) are larger than the image ({:#x})",
            exe.size_of_image
        )));
    }
    let callback_list = match callbacks_va {
        0 => None,
        va => Some(va_to_rva(exe, va)?),
    };
    let callbacks = match callback_list {
        None => Vec::new(),
        Some(list) => read_callbacks(exe, list, MAX_CALLBACKS)?,
    };
    Ok(Some(Tls {
        // check_span proved start + len is inside the image, so it fits a u32.
        template: start..start + len as u32,
        zero_fill,
        index_rva,
        callbacks,
        callback_list,
    }))
}

/// The zero-terminated list of callback addresses at `list`, as RVAs; at
/// most `max` of them.
fn read_callbacks(exe: &Executable, list: u32, max: u32) -> Result<Vec<u32>, LoadError> {
    let mut callbacks = Vec::new();
    loop {
        // Up to `max`, checked before each push.
        let i = callbacks.len() as u32;
        // Entry i - 1 was read inside the image (under 2^30 bytes), so this
        // cannot overflow.
        let va = exe.u64_at_rva(list + i * CALLBACK_SIZE, WHAT)?;
        if va == 0 {
            return Ok(callbacks);
        }
        if i == max {
            return Err(malformed(format!("more than {max} callbacks")));
        }
        callbacks.push(va_to_rva(exe, va)?);
    }
}

/// An address at the preferred base, as an RVA inside the image.
fn va_to_rva(exe: &Executable, va: u64) -> Result<u32, LoadError> {
    exe.va_to_rva(va, WHAT)
}

fn malformed(detail: String) -> LoadError {
    malformed_in(WHAT, detail)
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
        assert_eq!(
            tls.callback_list,
            Some(testpe::rdata_rva(testpe::TLS_CALLBACKS))
        );
    }

    #[test]
    fn a_block_larger_than_the_image_is_refused() {
        let f = tls_file(|f| testpe::put32(f, tls_field(field::ZERO_FILL), u32::MAX));
        let e = Executable::parse(&f).unwrap_err();
        assert!(e.to_string().contains("larger than the image"), "{e}");
        // The largest block that fits is accepted.
        let fits = TestPe::SIZE_OF_IMAGE - testpe::TLS_TEMPLATE_SIZE;
        let f = tls_file(|f| testpe::put32(f, tls_field(field::ZERO_FILL), fits));
        assert_eq!(Executable::parse(&f).unwrap().tls.unwrap().zero_fill, fits);
    }

    #[test]
    fn absent_without_directory() {
        let file = TestPe::new().build();
        assert_eq!(Executable::parse(&file).unwrap().tls, None);
    }

    #[test]
    fn no_callback_list_means_no_callbacks() {
        let f = tls_file(|f| put64(f, tls_field(field::CALLBACKS), 0));
        let tls = Executable::parse(&f).unwrap().tls.unwrap();
        assert!(tls.callbacks.is_empty());
        assert_eq!(tls.callback_list, None);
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

    const IMAGE_END: u64 = TestPe::IMAGE_BASE + TestPe::SIZE_OF_IMAGE as u64;

    fn tls_err(off: u32, va: u64) -> String {
        let f = tls_file(|f| put64(f, tls_field(off), va));
        Executable::parse(&f).unwrap_err().to_string()
    }

    fn tls_ok(off: u32, va: u64) -> Tls {
        let f = tls_file(|f| put64(f, tls_field(off), va));
        Executable::parse(&f).unwrap().tls.unwrap()
    }

    #[test]
    fn template_ending_at_the_image_end_is_accepted() {
        let tls = tls_ok(field::END, IMAGE_END);
        assert_eq!(tls.template.end, TestPe::SIZE_OF_IMAGE);
    }

    #[test]
    fn template_ending_past_the_image_is_refused() {
        let e = tls_err(field::END, IMAGE_END + 0x10);
        assert!(e.contains("outside the image"), "{e}");
    }

    #[test]
    fn empty_template_is_accepted() {
        let start = TestPe::IMAGE_BASE + TestPe::DATA_RVA as u64 + 0x100;
        assert!(tls_ok(field::END, start).template.is_empty());
    }

    #[test]
    fn index_slot_must_fit_in_the_image() {
        let last = IMAGE_END - INDEX_SIZE;
        assert_eq!(
            tls_ok(field::INDEX, last).index_rva as u64,
            last - TestPe::IMAGE_BASE
        );
        let e = tls_err(field::INDEX, IMAGE_END - 1);
        assert!(e.contains("outside the image"), "{e}");
    }

    #[test]
    fn callback_outside_the_image_is_refused() {
        let f = tls_file(|f| put64(f, testpe::rdata_file(testpe::TLS_CALLBACKS), IMAGE_END));
        let e = Executable::parse(&f).unwrap_err();
        assert!(e.to_string().contains("outside the image"), "{e}");
    }

    #[test]
    fn callback_count_is_capped() {
        // Two callbacks: allowed with a cap of 2, refused with a cap of 1.
        let f = tls_file(|f| {
            put64(
                f,
                testpe::rdata_file(testpe::TLS_CALLBACKS + CALLBACK_SIZE),
                TestPe::IMAGE_BASE + TestPe::TEXT_RVA as u64,
            )
        });
        let exe = Executable::parse(&f).unwrap();
        let list = testpe::rdata_rva(testpe::TLS_CALLBACKS);
        assert_eq!(read_callbacks(&exe, list, 2).unwrap().len(), 2);
        let e = read_callbacks(&exe, list, 1).unwrap_err();
        assert!(e.to_string().contains("more than 1 callbacks"), "{e}");
    }

    #[test]
    fn short_directory_is_refused() {
        let f = tls_file(|f| {
            testpe::set_directory(
                f,
                dir::TLS,
                testpe::rdata_rva(testpe::TLS_DIRECTORY),
                field::DIRECTORY_SIZE - 1,
            )
        });
        let e = Executable::parse(&f).unwrap_err();
        assert!(e.to_string().contains("under the"), "{e}");
    }

    #[test]
    fn default_callback_cap_is_max_callbacks() {
        let count = MAX_CALLBACKS + 1;
        let mut f = TestPe::new().with_tls().build();
        let (rva, at) = testpe::grow_last_section(&mut f, (count + 1) * CALLBACK_SIZE);
        let text = TestPe::IMAGE_BASE + TestPe::TEXT_RVA as u64;
        for i in 0..count as usize {
            put64(&mut f, at + i * CALLBACK_SIZE as usize, text);
        }
        put64(
            &mut f,
            tls_field(field::CALLBACKS),
            TestPe::IMAGE_BASE + rva as u64,
        );
        let e = Executable::parse(&f).unwrap_err().to_string();
        assert!(
            e.contains(&format!("more than {MAX_CALLBACKS} callbacks")),
            "{e}"
        );
    }
}
