//! The bytes of one buffer that work replay refused left stale, each with
//! the work that first left it so (docs/shader-draw-form.md §12.4 step 47).
//!
//! A buffer the title's GPU opens for unordered access can be large and
//! shared: a per-frame ring that holds tables, views and indirect arguments
//! under one barrier address. A refused writer of one view in it leaves
//! only that view's bytes stale, so an argument elsewhere in the buffer is
//! still read. The ranges are disjoint, and a byte keeps the first work
//! that left it stale until the buffer is opened again.

use super::indirect::Staler;
use std::collections::BTreeMap;

/// The most stale ranges one buffer holds: past it the buffer is taken as
/// stale whole. A range is a map entry of about 48 bytes, so a buffer holds
/// at most about 200 KiB of them; a reopening drops them.
pub(super) const STALE_RANGES_EACH_BUFFER: usize = 4096;

/// An insert that would hold more than [`STALE_RANGES_EACH_BUFFER`]
/// ranges: nothing was inserted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Full;

/// Disjoint stale byte ranges of one buffer, each with its first staler.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct StaleBytes {
    /// First byte to (end, first staler); ranges never overlap, and two
    /// that touch have different stalers.
    ranges: BTreeMap<u64, (u64, Staler)>,
}

impl StaleBytes {
    /// Leaves the `bytes` at `at` stale by `staler` where they are not
    /// stale already, so an earlier staler keeps its bytes. Returns the
    /// change in the number of ranges held, or `Err(Full)`, inserting
    /// nothing, when it would hold more than [`STALE_RANGES_EACH_BUFFER`].
    /// Ends saturate to an exclusive `u64::MAX`, so the byte at `u64::MAX`
    /// is never stale: no title address reaches it.
    pub(super) fn insert(&mut self, at: u64, bytes: u64, staler: Staler) -> Result<isize, Full> {
        let gaps = self.gaps(at, at.saturating_add(bytes));
        // Each gap is one range, less one for each neighbour it joins.
        let added: isize = gaps
            .iter()
            .map(|&(start, end)| {
                let joins = isize::from(self.left_of(start, staler).is_some())
                    + isize::from(self.right_of(end, staler).is_some());
                1 - joins
            })
            .sum();
        if self.ranges.len() as isize + added > STALE_RANGES_EACH_BUFFER as isize {
            return Err(Full);
        }
        for (mut start, mut end) in gaps {
            if let Some(left) = self.left_of(start, staler) {
                self.ranges.remove(&left);
                start = left;
            }
            if let Some(right_end) = self.right_of(end, staler) {
                self.ranges.remove(&end);
                end = right_end;
            }
            self.ranges.insert(start, (end, staler));
        }
        Ok(added)
    }

    /// The bytes of `[at, end)` no range holds, lowest first.
    fn gaps(&self, at: u64, end: u64) -> Vec<(u64, u64)> {
        let mut gaps = Vec::new();
        let mut cursor = at;
        let before = self.ranges.range(..at).next_back();
        if let Some((_, &(before_end, _))) = before {
            cursor = cursor.max(before_end);
        }
        for (&start, &(range_end, _)) in self.ranges.range(at..end) {
            if start > cursor {
                gaps.push((cursor, start));
            }
            cursor = cursor.max(range_end);
        }
        if cursor < end {
            gaps.push((cursor, end));
        }
        gaps
    }

    /// The first byte of the range of `staler` that ends at `at`, if any.
    fn left_of(&self, at: u64, staler: Staler) -> Option<u64> {
        let (&start, &(end, by)) = self.ranges.range(..at).next_back()?;
        (end == at && by == staler).then_some(start)
    }

    /// The end of the range of `staler` that starts at `at`, if any.
    fn right_of(&self, at: u64, staler: Staler) -> Option<u64> {
        let &(end, by) = self.ranges.get(&at)?;
        (by == staler).then_some(end)
    }

    /// The first staler of the lowest stale byte among the `bytes` at `at`:
    /// `None` when none of them is stale, or `bytes` is 0.
    pub(super) fn first_overlapping(&self, at: u64, bytes: u64) -> Option<Staler> {
        let end = at.saturating_add(bytes);
        if let Some((_, &(before_end, staler))) = self.ranges.range(..=at).next_back() {
            if before_end > at && bytes != 0 {
                return Some(staler);
            }
        }
        let (_, &(_, staler)) = self.ranges.range(at..end).next()?;
        Some(staler)
    }

    /// How many ranges it holds.
    pub(super) fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Forgets every range.
    pub(super) fn clear(&mut self) {
        self.ranges.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::super::fixtures::Steps;
    use super::super::indirect::StaledBy;
    use super::*;

    const FIRST: Staler = (Some(1), StaledBy::BeforeFirstRecord);
    const SECOND: Staler = (Some(2), StaledBy::BeforeFirstRecord);
    /// An indirect argument's bytes: three u32 counts.
    const ARGUMENT_BYTES: u64 = 12;

    /// Its ranges, lowest first.
    fn held(stale: &StaleBytes) -> Vec<(u64, u64, Staler)> {
        stale
            .ranges
            .iter()
            .map(|(&s, &(e, by))| (s, e, by))
            .collect()
    }

    #[test]
    fn a_range_is_stale_from_its_first_byte_to_its_last() {
        let mut stale = StaleBytes::default();
        assert_eq!(stale.insert(0x100, 0x20, FIRST), Ok(1));
        assert_eq!(
            stale.first_overlapping(0x100 - ARGUMENT_BYTES, ARGUMENT_BYTES),
            None
        );
        assert_eq!(
            stale.first_overlapping(0x100 - ARGUMENT_BYTES + 1, ARGUMENT_BYTES),
            Some(FIRST)
        );
        assert_eq!(stale.first_overlapping(0x100, 1), Some(FIRST));
        assert_eq!(stale.first_overlapping(0x11f, 1), Some(FIRST));
        assert_eq!(stale.first_overlapping(0x11f, ARGUMENT_BYTES), Some(FIRST));
        assert_eq!(stale.first_overlapping(0x120, ARGUMENT_BYTES), None);
    }

    #[test]
    fn an_insert_fills_only_the_gaps_and_keeps_earlier_stalers() {
        let mut stale = StaleBytes::default();
        stale.insert(0x10, 0x10, FIRST).unwrap();
        stale.insert(0x30, 0x10, FIRST).unwrap();
        assert_eq!(stale.insert(0x0, 0x50, SECOND), Ok(3));
        assert_eq!(
            held(&stale),
            [
                (0x0, 0x10, SECOND),
                (0x10, 0x20, FIRST),
                (0x20, 0x30, SECOND),
                (0x30, 0x40, FIRST),
                (0x40, 0x50, SECOND),
            ]
        );
        assert_eq!(
            stale.first_overlapping(0x18, 0x10),
            Some(FIRST),
            "the lowest byte's"
        );
        assert_eq!(stale.first_overlapping(0x28, 0x10), Some(SECOND));
    }

    #[test]
    fn touching_ranges_of_one_staler_are_one_range_and_of_two_stay_apart() {
        let mut stale = StaleBytes::default();
        stale.insert(0x10, 0x10, FIRST).unwrap();
        assert_eq!(stale.insert(0x30, 0x10, FIRST), Ok(1));
        assert_eq!(stale.insert(0x20, 0x10, FIRST), Ok(-1), "joins both");
        assert_eq!(held(&stale), [(0x10, 0x40, FIRST)]);
        assert_eq!(stale.insert(0x40, 0x10, SECOND), Ok(1));
        assert_eq!(stale.insert(0x0, 0x10, SECOND), Ok(1));
        assert_eq!(stale.len(), 3);
    }

    #[test]
    fn the_same_view_refused_again_adds_nothing() {
        let mut stale = StaleBytes::default();
        stale.insert(0x40, 0x100, FIRST).unwrap();
        let before = stale.clone();
        assert_eq!(stale.insert(0x40, 0x100, FIRST), Ok(0));
        assert_eq!(stale.insert(0x40, 0x100, SECOND), Ok(0));
        assert_eq!(stale, before);
    }

    #[test]
    fn no_bytes_insert_nothing_and_overlap_nothing() {
        let mut stale = StaleBytes::default();
        assert_eq!(stale.insert(0x10, 0, FIRST), Ok(0));
        assert_eq!(stale.len(), 0);
        stale.insert(0x10, 0x10, FIRST).unwrap();
        assert_eq!(stale.first_overlapping(0x18, 0), None);
        assert_eq!(stale.first_overlapping(0x10, 0), None);
    }

    #[test]
    fn a_range_ending_at_the_top_of_the_address_space_saturates() {
        let mut stale = StaleBytes::default();
        assert_eq!(stale.insert(u64::MAX - 4, 0x100, FIRST), Ok(1));
        assert_eq!(held(&stale), [(u64::MAX - 4, u64::MAX, FIRST)]);
        assert_eq!(
            stale.first_overlapping(u64::MAX - 1, ARGUMENT_BYTES),
            Some(FIRST)
        );
        assert_eq!(stale.insert(u64::MAX - 8, 0x100, SECOND), Ok(1));
        assert_eq!(stale.first_overlapping(u64::MAX - 8, 1), Some(SECOND));
        // The end is exclusive: the last byte is never stale.
        let mut top = StaleBytes::default();
        assert_eq!(top.insert(u64::MAX, 4, FIRST), Ok(0));
        assert_eq!(top.len(), 0);
    }

    #[test]
    fn an_insert_past_the_cap_is_refused_whole() {
        let mut stale = StaleBytes::default();
        let stalers = [FIRST, SECOND];
        for n in 0..STALE_RANGES_EACH_BUFFER as u64 {
            // Touching ranges of alternating stalers: none joins.
            stale.insert(n, 1, stalers[n as usize % 2]).unwrap();
        }
        let full = stale.clone();
        let next = STALE_RANGES_EACH_BUFFER as u64;
        assert_eq!(stale.insert(next + 1, 1, FIRST), Err(Full));
        assert_eq!(stale, full, "nothing inserted");
        // One that joins a neighbour adds no range, so it fits.
        let last = stalers[(next as usize - 1) % 2];
        assert_eq!(stale.insert(next, 1, last), Ok(0));
        stale.clear();
        assert_eq!(stale.len(), 0);
    }

    #[test]
    fn ranges_match_a_byte_map_over_seeded_inserts() {
        const SEEDS: u64 = 64;
        const INSERTS_EACH: usize = 200;
        /// The small address space the inserts land in.
        const SPACE: u64 = 256;
        const WIDEST: u64 = 40;
        let stalers = [FIRST, SECOND, (Some(3), StaledBy::BeforeFirstRecord)];
        for seed in 0..SEEDS {
            let mut steps = Steps(seed);
            let mut stale = StaleBytes::default();
            let mut model: BTreeMap<u64, Staler> = BTreeMap::new();
            for _ in 0..INSERTS_EACH {
                let at = steps.below(SPACE);
                let bytes = steps.below(WIDEST);
                let staler = stalers[steps.below(3) as usize];
                let len = stale.len() as isize;
                let added = stale.insert(at, bytes, staler).unwrap();
                assert_eq!(stale.len() as isize, len + added, "seed {seed}");
                for byte in at..at + bytes {
                    model.entry(byte).or_insert(staler);
                }
                for window in 0..SPACE + WIDEST {
                    let expected = model
                        .range(window..window + ARGUMENT_BYTES)
                        .next()
                        .map(|(_, &staler)| staler);
                    let found = stale.first_overlapping(window, ARGUMENT_BYTES);
                    assert_eq!(found, expected, "seed {seed} at {window:#x}");
                }
                let ranges = held(&stale);
                for pair in ranges.windows(2) {
                    let [(_, end, by), (start, _, next_by)] = [pair[0], pair[1]];
                    assert!(end <= start, "seed {seed}: overlap {pair:?}");
                    assert!(
                        end < start || by != next_by,
                        "seed {seed}: unjoined {pair:?}"
                    );
                }
            }
        }
    }
}
