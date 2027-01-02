//! What a compute program's first made dispatch left and read, as pure
//! logic for its log lines (docs/shader-draw-form.md §12.4 step 49):
//! each buffer it names summarized whole once it has run
//! ([`BufferSummary`]), and the view heap's records its root constants
//! may index, each with whether the host wrote it ([`heap_records`],
//! [`heap_record_said`]), which a description's first made draw logs too
//! (step 104). Evidence only, but for [`heap_records`]: a dispatch is also
//! given regions by the records it picks (step 52).

use super::view::{record, BufferView, NullView, DESCRIPTOR_BYTES, RECORD_TAG, WRITABLE_TAG};
use super::{MESH_ARGUMENT_BYTES, WORD_BYTES};
use std::collections::BTreeMap;
use std::fmt;

/// The bytes of one record of a buffer that is not structured, as its
/// summary counts records: an indirect mesh arguments buffer's record
/// (§12.4 step 49 plan, blocker 1).
pub const ARGUMENT_RECORD_BYTES: usize = 32;

/// The records with an x not 0 a summary lists, the first ones.
pub const RECORDS_LISTED: usize = 8;

/// The view heap records one line reads at most, so a program with many
/// root constants does not flood the log.
pub const HEAP_RECORDS_READ: usize = 16;

/// The dwords of one view heap record.
pub const HEAP_RECORD_DWORDS: usize = DESCRIPTOR_BYTES / WORD_BYTES;

/// A buffer's dwords, summarized whole: how many are not 0 and the first,
/// and its records read as indirect arguments, whose first dword is x.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferSummary {
    /// The dwords read.
    pub dwords: usize,
    /// Those not 0.
    pub nonzero: usize,
    /// The index of the first not 0, `None` when all are 0.
    pub first_nonzero: Option<usize>,
    /// The bytes of one record.
    pub record_bytes: usize,
    /// The whole records read.
    pub records: usize,
    /// The records whose first dword, x, is not 0.
    pub with_x: usize,
    /// The first [`RECORDS_LISTED`] of those, each its index and x.
    pub first_with_x: Vec<(usize, u32)>,
}

impl BufferSummary {
    /// The summary of `dwords`, read as records of `record_bytes` (a
    /// whole number of dwords, at least one); a part record at the end is
    /// counted in the dwords only. Taken one dword at a time, so a large
    /// buffer is never held whole.
    pub fn of(dwords: impl IntoIterator<Item = u32>, record_bytes: usize) -> BufferSummary {
        let record_dwords = (record_bytes / WORD_BYTES).max(1);
        let mut summary = BufferSummary {
            dwords: 0,
            nonzero: 0,
            first_nonzero: None,
            record_bytes: record_dwords * WORD_BYTES,
            records: 0,
            with_x: 0,
            first_with_x: Vec::new(),
        };
        // The x of the record being read, counted once the record is whole.
        let mut x = 0;
        for (n, dword) in dwords.into_iter().enumerate() {
            if dword != 0 {
                summary.nonzero += 1;
                summary.first_nonzero.get_or_insert(n);
            }
            let place = n % record_dwords;
            if place == 0 {
                x = dword;
            }
            if place == record_dwords - 1 {
                let index = summary.records;
                summary.records += 1;
                if x != 0 {
                    summary.with_x += 1;
                    if summary.first_with_x.len() < RECORDS_LISTED {
                        summary.first_with_x.push((index, x));
                    }
                }
            }
            summary.dwords = n + 1;
        }
        summary
    }
}

impl fmt::Display for BufferSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.first_nonzero {
            Some(first) => write!(
                f,
                "{} of {} dwords not 0, the first at dword {first}",
                self.nonzero, self.dwords
            )?,
            None => write!(f, "all {} dwords 0", self.dwords)?,
        }
        write!(
            f,
            "; {} of {} {}-byte records with x not 0",
            self.with_x, self.records, self.record_bytes
        )?;
        if !self.first_with_x.is_empty() {
            let listed: Vec<_> = self
                .first_with_x
                .iter()
                .map(|(index, x)| format!("{index}:{x}"))
                .collect();
            write!(f, ", first [{}]", listed.join(" "))?;
        }
        Ok(())
    }
}

/// The bytes of one record of `view` as its summary reads it: its stride
/// (a structured view's, or a typed read-only one's element) when that is
/// whole dwords and holds an argument's three counts, else
/// [`ARGUMENT_RECORD_BYTES`].
pub fn record_bytes(view: &BufferView) -> usize {
    let stride = view.stride as usize;
    if stride >= MESH_ARGUMENT_BYTES as usize && stride % WORD_BYTES == 0 {
        stride
    } else {
        ARGUMENT_RECORD_BYTES
    }
}

/// A view heap record a root constant may index: the root parameter, the
/// constant's place in it, and its value, the record's index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapIndex {
    /// The root parameter the constant is bound at.
    pub parameter: u32,
    /// The constant's place among the parameter's values.
    pub word: usize,
    /// Its value: the index of a record of the heap.
    pub record: u32,
}

/// The view heap records of a heap of `records` records that the root
/// `constants` may index: each value below `records`, once, in parameter
/// and word order, the first [`HEAP_RECORDS_READ`], and how many more fit
/// and were not taken. Which constants a program uses as heap indexes is
/// not known, so every one that fits is taken.
pub fn heap_records(constants: &BTreeMap<u32, Vec<u32>>, records: u64) -> (Vec<HeapIndex>, usize) {
    let mut taken: Vec<HeapIndex> = Vec::new();
    let mut more: Vec<u32> = Vec::new();
    for (&parameter, values) in constants {
        for (word, &record) in values.iter().enumerate() {
            let new = !taken.iter().any(|t| t.record == record) && !more.contains(&record);
            if u64::from(record) >= records || !new {
                continue;
            }
            if taken.len() < HEAP_RECORDS_READ {
                taken.push(HeapIndex {
                    parameter,
                    word,
                    record,
                });
            } else {
                more.push(record);
            }
        }
    }
    (taken, more.len())
}

/// What one view heap record at `index` holds, as its line says it: its
/// raw dwords and which of four it is: `host record`, the host's view
/// record exactly ([`BufferView::from_descriptor`]); `tag, not exact`,
/// a record tag in its place with a field the host would not write;
/// `null view`, the host's view of no resource ([`NullView::of`]); or
/// `no tag`, such as a free-list link.
pub fn heap_record_said(index: &HeapIndex, dwords: &[u32; HEAP_RECORD_DWORDS]) -> String {
    let bytes: Vec<u8> = dwords.iter().flat_map(|d| d.to_le_bytes()).collect();
    let tag = dwords[record::TAG / WORD_BYTES];
    let state = if BufferView::from_descriptor(&bytes).is_some() {
        "host record"
    } else if tag == RECORD_TAG || tag == WRITABLE_TAG {
        "tag, not exact"
    } else if NullView::of(*dwords).is_some() {
        "null view"
    } else {
        "no tag"
    };
    let raw: Vec<_> = dwords.iter().map(|d| format!("{d:#x}")).collect();
    format!(
        "record {} (root constant {}[{}]) [{}] {state}",
        index.record,
        index.parameter,
        index.word,
        raw.join(" ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::shader_view::Shape;

    const RECORD_DWORDS: usize = ARGUMENT_RECORD_BYTES / WORD_BYTES;

    #[test]
    fn an_all_zero_buffer_says_so() {
        let summary = BufferSummary::of([0; 4 * RECORD_DWORDS], ARGUMENT_RECORD_BYTES);
        assert_eq!(summary.first_nonzero, None);
        assert_eq!((summary.records, summary.with_x), (4, 0));
        assert_eq!(
            summary.to_string(),
            "all 32 dwords 0; 0 of 4 32-byte records with x not 0"
        );
    }

    #[test]
    fn a_record_past_the_old_window_is_found() {
        let mut dwords = vec![0; 1024 * RECORD_DWORDS];
        // Record 700's x, far past the first eight dwords once read.
        dwords[700 * RECORD_DWORDS] = 5;
        dwords[700 * RECORD_DWORDS + 1] = 1;
        let summary = BufferSummary::of(dwords.iter().copied(), ARGUMENT_RECORD_BYTES);
        assert_eq!(summary.nonzero, 2);
        assert_eq!(summary.first_nonzero, Some(700 * RECORD_DWORDS));
        assert_eq!(
            (summary.with_x, summary.first_with_x.clone()),
            (1, vec![(700, 5)])
        );
        assert!(
            summary
                .to_string()
                .ends_with("1 of 1024 32-byte records with x not 0, first [700:5]"),
            "{summary}"
        );
    }

    #[test]
    fn only_x_counts_a_record_and_the_first_eight_are_listed() {
        let mut dwords = vec![0; 12 * RECORD_DWORDS];
        for record in 0..12 {
            // y and z of a cleared record, [0, 1, 1].
            dwords[record * RECORD_DWORDS + 1] = 1;
            dwords[record * RECORD_DWORDS + 2] = 1;
        }
        let cleared = BufferSummary::of(dwords.iter().copied(), ARGUMENT_RECORD_BYTES);
        assert_eq!((cleared.nonzero, cleared.with_x), (24, 0));
        for record in 2..12 {
            dwords[record * RECORD_DWORDS] = record as u32;
        }
        let summary = BufferSummary::of(dwords.iter().copied(), ARGUMENT_RECORD_BYTES);
        assert_eq!(summary.with_x, 10);
        let listed: Vec<_> = (2..10).map(|n| (n, n as u32)).collect();
        assert_eq!(summary.first_with_x, listed);
    }

    #[test]
    fn a_part_record_counts_in_dwords_only_and_records_follow_a_stride() {
        let summary = BufferSummary::of([0, 0, 0, 9, 0], 12);
        assert_eq!((summary.dwords, summary.records), (5, 1));
        assert_eq!((summary.with_x, summary.nonzero), (0, 1));
        let summary = BufferSummary::of([0, 0, 0, 9, 0, 0], 12);
        assert_eq!(summary.first_with_x, [(1, 9)]);
        // A record of no whole dword is read as one dword.
        assert_eq!(BufferSummary::of([3, 0], 1).records, 2);
    }

    #[test]
    fn a_structured_view_s_records_are_its_elements() {
        let view = |stride| BufferView {
            address: 0x1000,
            elements: 4,
            stride,
            format_code: 0,
            writable: true,
        };
        assert_eq!(record_bytes(&view(16)), 16);
        assert_eq!(record_bytes(&view(12)), 12);
        assert_eq!(record_bytes(&view(0)), ARGUMENT_RECORD_BYTES, "raw");
        assert_eq!(record_bytes(&view(4)), ARGUMENT_RECORD_BYTES, "no argument");
        assert_eq!(record_bytes(&view(14)), ARGUMENT_RECORD_BYTES, "part dword");
    }

    #[test]
    fn heap_records_are_the_constants_that_fit_once_each() {
        let constants = BTreeMap::from([(0, vec![3, 70, 3]), (2, vec![9, 2])]);
        let (taken, more) = heap_records(&constants, 64);
        assert_eq!(more, 0);
        let records: Vec<_> = taken.iter().map(|t| t.record).collect();
        assert_eq!(records, [3, 9, 2], "70 is past the heap, 3 taken once");
        assert_eq!(
            taken[1],
            HeapIndex {
                parameter: 2,
                word: 0,
                record: 9
            }
        );
        assert!(heap_records(&constants, 0).0.is_empty(), "no heap records");
        // 100 values, one twice and one past the heap: 16 taken, 82 more.
        let mut values: Vec<u32> = (0..100).collect();
        values.extend([40, 5000]);
        let many = BTreeMap::from([(0, values)]);
        let (taken, more) = heap_records(&many, 1000);
        assert_eq!(
            (taken.len(), more),
            (HEAP_RECORDS_READ, 100 - HEAP_RECORDS_READ)
        );
    }

    #[test]
    fn a_heap_record_says_its_dwords_and_whether_the_host_wrote_it() {
        let index = HeapIndex {
            parameter: 1,
            word: 0,
            record: 5,
        };
        let link = [6, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(
            heap_record_said(&index, &link),
            "record 5 (root constant 1[0]) [0x6 0x0 0x0 0x0 0x0 0x0 0x0 0x0] no tag"
        );
        let view = BufferView {
            address: 0x10_0000,
            elements: 8,
            stride: 16,
            format_code: 0,
            writable: false,
        };
        let bytes = view.descriptor();
        let dwords: [u32; HEAP_RECORD_DWORDS] = std::array::from_fn(|n| {
            u32::from_le_bytes(bytes[n * WORD_BYTES..][..WORD_BYTES].try_into().unwrap())
        });
        assert!(heap_record_said(&index, &dwords).ends_with("] host record"));
        let mut odd = dwords;
        // The tag kept, the reserved dword set: not a record the host writes.
        odd[6] = 1;
        assert!(heap_record_said(&index, &odd).ends_with("] tag, not exact"));
        // A view of no resource, and one of its dwords changed.
        for null in [NullView::Buffer, NullView::Image(Shape::Volume)] {
            let mut words = null.words();
            assert!(heap_record_said(&index, &words).ends_with("] null view"));
            words[2] ^= 1;
            assert!(heap_record_said(&index, &words).ends_with("] no tag"));
        }
    }
}
