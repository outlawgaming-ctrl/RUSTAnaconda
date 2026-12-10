//! The pool touch census (docs/shader-draw-form.md §12.4 step 67.9), as
//! pure logic: which of the queue's pool pages the CPU touched between two
//! samples, through which kind of view, and which stayed untouched for a
//! run of samples (the cold set a later trim could hand back to Windows).
//!
//! Each sample gives, for every view of pool pages, which 4 KiB frames of
//! each 64 KiB page were in the working set before the census trimmed the
//! view and which stayed after. A frame present before was touched since
//! the last trim, unless it stayed through that trim (then its presence
//! proves nothing). A pool page is touched when any frame of it is, through
//! any view: three views of one page roll up to that one page.

use std::collections::HashMap;

/// A pool page's bytes: the console's physical page.
pub const POOL_PAGE_BYTES: u64 = 64 << 10;
/// A host page's bytes: the working set's grain.
pub const FRAME_BYTES: u64 = 4 << 10;
/// The runs of untouched samples the cold set is counted at.
pub const COLD_AFTER: [u32; 4] = [1, 2, 4, 8];

/// The kind of view a pool page is seen through, from the range it lies in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alias {
    /// The range the device registered as the queue's pool.
    Pool,
    /// A range that is neither: the title's CPU slots for pool pages.
    Twin,
    /// A GPU-visible range: the queue's page mappings and the host
    /// readers (resolver, root tables) that read through them.
    Gpu,
}

impl Alias {
    /// Every kind, in the order the counts keep them.
    pub const ALL: [Alias; 3] = [Alias::Pool, Alias::Twin, Alias::Gpu];

    fn index(self) -> usize {
        self as usize
    }
}

/// One view at one sample: where it is, the pool page it starts at, and one
/// mask of present 4 KiB frames per 64 KiB page, before and after the
/// trim (bit `i` is frame `i` of the page).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewSample {
    pub alias: Alias,
    /// The view's address: its pages' frames are keyed by it.
    pub at: u64,
    /// The pool page the view starts at; page `i` of the view is `page + i`.
    pub page: u64,
    pub before: Vec<u16>,
    pub after: Vec<u16>,
    /// The OS refused the view's query or trim: its masks are unread, so
    /// its pages are held out of the cold set (counted as not quiet), not
    /// counted untouched.
    pub refused: bool,
}

/// What one sample found, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rollup {
    /// The sample's number, from 1.
    pub sample: u64,
    /// Distinct pool pages any view maps.
    pub live: u64,
    /// Distinct pool pages touched since the last sample, through any view.
    pub touched: u64,
    /// Distinct pool pages touched through each kind of view
    /// ([`Alias::ALL`] order); a page touched through two kinds counts in
    /// both.
    pub touched_by: [u64; 3],
    /// Bytes of 4 KiB frames still in the working set after the trim, by
    /// kind of view, summed per view: a frame present through two aliases
    /// counts twice, so this is not comparable with the distinct pages.
    pub kept_by: [u64; 3],
    /// Distinct pool pages with any frame still present after the trim,
    /// through any view.
    pub kept: u64,
    /// Distinct pool pages untouched for at least each of [`COLD_AFTER`]
    /// samples in a row. A page with a frame the trim left, or seen through
    /// a refused view, is never cold: a trim could not hand it back.
    pub cold: [u64; 4],
}

/// The census's memory between samples.
#[derive(Debug, Default)]
pub struct Census {
    samples: u64,
    /// Untouched samples in a row, by pool page; a page no view maps is
    /// dropped, so one mapped again starts afresh.
    quiet: HashMap<u64, u32>,
    /// The frames that stayed through the last trim, by the address of
    /// their 64 KiB page in a view.
    kept: HashMap<u64, u16>,
}

impl Census {
    /// Takes one sample of `views` and rolls it up per pool page.
    pub fn sample(&mut self, views: &[ViewSample]) -> Rollup {
        self.samples += 1;
        // By pool page: touched through each kind, a frame the trim left,
        // and a refused view.
        let mut touched: HashMap<u64, ([bool; 3], bool, bool)> = HashMap::new();
        let mut kept = HashMap::new();
        let mut kept_by = [0u64; 3];
        for view in views {
            let pages = view.before.iter().zip(&view.after);
            for (i, (&before, &after)) in pages.enumerate() {
                let at = view.at + i as u64 * POOL_PAGE_BYTES;
                let stayed = self.kept.get(&at).copied().unwrap_or(0);
                let (by, left, refused) = touched.entry(view.page + i as u64).or_default();
                by[view.alias.index()] |= before & !stayed != 0;
                *left |= after != 0;
                *refused |= view.refused;
                if after != 0 {
                    kept.insert(at, after);
                    kept_by[view.alias.index()] += u64::from(after.count_ones()) * FRAME_BYTES;
                }
            }
        }
        self.kept = kept;
        let quiet = std::mem::take(&mut self.quiet);
        let mut rollup = Rollup {
            sample: self.samples,
            live: touched.len() as u64 * POOL_PAGE_BYTES,
            kept_by,
            ..Rollup::default()
        };
        for (&page, &(by, left, refused)) in &touched {
            let any = by.iter().any(|&t| t);
            let held = left || refused;
            // A page that was not mapped at the last sample is new: not cold.
            let run = match quiet.get(&page) {
                Some(&run) if !any && !held => run + 1,
                _ => 0,
            };
            rollup.kept += u64::from(left) * POOL_PAGE_BYTES;
            if any {
                rollup.touched += POOL_PAGE_BYTES;
            }
            for (count, t) in rollup.touched_by.iter_mut().zip(by) {
                *count += u64::from(t) * POOL_PAGE_BYTES;
            }
            for (count, &after) in rollup.cold.iter_mut().zip(&COLD_AFTER) {
                *count += u64::from(run >= after) * POOL_PAGE_BYTES;
            }
            self.quiet.insert(page, run);
        }
        rollup
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = POOL_PAGE_BYTES;

    fn view(alias: Alias, at: u64, page: u64, before: &[u16], after: &[u16]) -> ViewSample {
        ViewSample {
            alias,
            at,
            page,
            before: before.to_vec(),
            after: after.to_vec(),
            refused: false,
        }
    }

    #[test]
    fn an_empty_sample_counts_nothing() {
        let mut census = Census::default();
        let rollup = census.sample(&[]);
        assert_eq!(
            rollup,
            Rollup {
                sample: 1,
                ..Rollup::default()
            }
        );
    }

    #[test]
    fn three_aliases_of_one_page_roll_up_to_that_page() {
        let mut census = Census::default();
        let rollup = census.sample(&[
            view(Alias::Pool, 0x10_0000, 7, &[1], &[0]),
            view(Alias::Twin, 0x20_0000, 7, &[0], &[0]),
            view(Alias::Gpu, 0x30_0000, 7, &[0x8000], &[0]),
        ]);
        assert_eq!(rollup.live, PAGE);
        assert_eq!(rollup.touched, PAGE);
        assert_eq!(rollup.touched_by, [PAGE, 0, PAGE]);
    }

    #[test]
    fn one_present_frame_marks_its_whole_page() {
        let mut census = Census::default();
        let rollup = census.sample(&[view(Alias::Pool, 0, 0, &[0, 0b100, 0], &[0, 0, 0])]);
        assert_eq!(rollup.live, 3 * PAGE);
        assert_eq!(rollup.touched, PAGE);
    }

    #[test]
    fn a_page_untouched_sample_after_sample_grows_cold() {
        let mut census = Census::default();
        let quiet = [view(Alias::Pool, 0, 3, &[0], &[0])];
        // The first sample sees the page new.
        assert_eq!(census.sample(&quiet).cold, [0; 4]);
        let colds: Vec<[u64; 4]> = (0..8).map(|_| census.sample(&quiet).cold).collect();
        assert_eq!(colds[0], [PAGE, 0, 0, 0]);
        assert_eq!(colds[1], [PAGE, PAGE, 0, 0]);
        assert_eq!(colds[3], [PAGE, PAGE, PAGE, 0]);
        assert_eq!(colds[7], [PAGE; 4]);
        // A touch makes it warm again.
        let touch = [view(Alias::Gpu, 0, 3, &[1], &[0])];
        assert_eq!(census.sample(&touch).cold, [0; 4]);
    }

    #[test]
    fn a_new_view_s_page_is_not_cold() {
        let mut census = Census::default();
        census.sample(&[view(Alias::Pool, 0, 1, &[0], &[0])]);
        let rollup = census.sample(&[
            view(Alias::Pool, 0, 1, &[0], &[0]),
            view(Alias::Twin, PAGE * 8, 2, &[0], &[0]),
        ]);
        assert_eq!(rollup.cold, [PAGE, 0, 0, 0]);
        assert_eq!(rollup.live, 2 * PAGE);
    }

    #[test]
    fn a_vanished_view_s_page_starts_afresh_when_mapped_again() {
        let mut census = Census::default();
        let quiet = [view(Alias::Pool, 0, 4, &[0], &[0])];
        census.sample(&quiet);
        census.sample(&quiet);
        let gone = census.sample(&[]);
        assert_eq!(gone.live, 0);
        assert_eq!(gone.cold, [0; 4]);
        assert_eq!(census.sample(&quiet).cold, [0; 4]);
    }

    #[test]
    fn frames_that_stayed_through_the_trim_are_no_touch_but_are_counted_kept() {
        let mut census = Census::default();
        let pinned = [view(Alias::Gpu, 0x40_0000, 9, &[0xffff], &[0xffff])];
        let first = census.sample(&pinned);
        assert_eq!(first.kept_by, [0, 0, 16 * FRAME_BYTES]);
        assert_eq!(first.touched, PAGE);
        // Still present only because the trim left them: not a touch, and
        // not cold either, as a trim cannot hand them back.
        let second = census.sample(&pinned);
        assert_eq!(second.touched, 0);
        assert_eq!(second.kept, PAGE);
        assert_eq!(second.cold, [0; 4]);
        // A frame that came back after a trim that removed it is a touch.
        let mut census = Census::default();
        census.sample(&[view(Alias::Gpu, 0x40_0000, 9, &[0b11], &[0b01])]);
        let back = census.sample(&[view(Alias::Gpu, 0x40_0000, 9, &[0b11], &[0b01])]);
        assert_eq!(back.touched_by, [0, 0, PAGE]);
    }

    #[test]
    fn a_refused_view_s_page_is_neither_touched_nor_cold() {
        let mut census = Census::default();
        let quiet = [view(Alias::Pool, 0, 5, &[0], &[0])];
        census.sample(&quiet);
        assert_eq!(census.sample(&quiet).cold, [PAGE, 0, 0, 0]);
        let mut refused = view(Alias::Pool, 0, 5, &[0], &[0]);
        refused.refused = true;
        let rollup = census.sample(&[refused]);
        assert_eq!(rollup.touched, 0);
        assert_eq!(rollup.cold, [0; 4], "its run starts again");
    }
}
