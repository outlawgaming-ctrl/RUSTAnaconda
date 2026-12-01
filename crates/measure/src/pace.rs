//! How evenly frames reach the screen: the spread of the intervals between
//! presented frames, summed up once a second.
//!
//! A hitch is an interval longer than [`HITCH_NUMERATOR`] /
//! [`HITCH_DENOMINATOR`] of the frame interval the title asked for, so the
//! same limit means "missed a refresh" for a title that runs at 30, 60 or
//! 120 frames a second.

use std::fmt;
use std::time::{Duration, Instant};

/// How often [`Pacing::frame`] sums up the intervals.
pub const SUMMARY_PERIOD: Duration = Duration::from_secs(1);

/// An interval longer than `requested * HITCH_NUMERATOR / HITCH_DENOMINATOR`
/// is a hitch. Half an interval past the requested one: a frame that was
/// shown on time is never counted, and a frame that waited one more refresh
/// always is.
pub const HITCH_NUMERATOR: u32 = 3;
/// See [`HITCH_NUMERATOR`]: the limit is 3/2 of the requested interval.
pub const HITCH_DENOMINATOR: u32 = 2;

/// Percentiles a [`Spread`] reports.
const P50: usize = 50;
const P99: usize = 99;
const PERCENT: usize = 100;

/// The intervals between presented frames since the last summary.
#[derive(Clone, Debug)]
pub struct Pacing {
    hitch_limit: Duration,
    last: Option<Instant>,
    since: Option<Instant>,
    gaps: Vec<Duration>,
}

/// One summary's intervals: how many, their median, 99th percentile and
/// longest, and how many were hitches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    /// Intervals summed up: one per frame presented after the first.
    pub frames: usize,
    /// Median interval (nearest rank).
    pub p50: Duration,
    /// 99th percentile interval (nearest rank).
    pub p99: Duration,
    /// Longest interval.
    pub max: Duration,
    /// Intervals longer than [`Spread::hitch_limit`].
    pub hitches: usize,
    /// The interval past which one counted as a hitch.
    pub hitch_limit: Duration,
}

/// Milliseconds of `d`, for printing and for [`crate::Summary`] stats.
pub fn ms(d: Duration) -> f64 {
    const MS_PER_SECOND: f64 = 1000.0;
    d.as_secs_f64() * MS_PER_SECOND
}

impl fmt::Display for Spread {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "[pace] {} frames shown, interval ms p50 {:.1} p99 {:.1} max {:.1}, over {:.1} ms: {}",
            self.frames,
            ms(self.p50),
            ms(self.p99),
            ms(self.max),
            ms(self.hitch_limit),
            self.hitches
        )
    }
}

impl Pacing {
    /// Pacing for a title that asked for a frame every `requested`. Fails on
    /// a zero interval: every frame would be a hitch, and a zero rate read
    /// from config is how a frame loop turns into a busy spin.
    pub fn new(requested: Duration) -> Result<Pacing, String> {
        if requested.is_zero() {
            return Err("the requested frame interval is zero".into());
        }
        Ok(Pacing {
            hitch_limit: requested * HITCH_NUMERATOR / HITCH_DENOMINATOR,
            last: None,
            since: None,
            gaps: Vec::new(),
        })
    }

    /// The interval past which a frame counts as a hitch.
    pub fn hitch_limit(&self) -> Duration {
        self.hitch_limit
    }

    /// A frame was presented `at`; once [`SUMMARY_PERIOD`] has passed since
    /// the last summary, the summary of the intervals since.
    pub fn frame(&mut self, at: Instant) -> Option<Spread> {
        self.mark(at);
        let since = *self.since.get_or_insert(at);
        if at.saturating_duration_since(since) < SUMMARY_PERIOD {
            return None;
        }
        self.since = Some(at);
        self.take()
    }

    /// Notes one event `at`, for [`Pacing::take`] to sum up. A clock that
    /// steps back counts as no time, not a panic.
    pub fn mark(&mut self, at: Instant) {
        if let Some(last) = self.last.replace(at) {
            self.gaps.push(at.saturating_duration_since(last));
        }
    }

    /// The spread of the intervals since the last take, none for none. Call
    /// it at the end of a run so the last part second is not lost.
    pub fn take(&mut self) -> Option<Spread> {
        spread(std::mem::take(&mut self.gaps), self.hitch_limit)
    }
}

/// The spread of `gaps`, none for none. Percentiles are nearest-rank.
fn spread(mut gaps: Vec<Duration>, hitch_limit: Duration) -> Option<Spread> {
    gaps.sort_unstable();
    let max = *gaps.last()?;
    let n = gaps.len();
    let rank = |p: usize| gaps[(n * p).div_ceil(PERCENT).max(1) - 1];
    Some(Spread {
        frames: n,
        p50: rank(P50),
        p99: rank(P99),
        max,
        hitches: gaps.iter().filter(|&&g| g > hitch_limit).count(),
        hitch_limit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// 16 ms asked for: the limit is 24 ms.
    fn sixteen() -> Pacing {
        Pacing::new(ms(16)).unwrap()
    }

    #[test]
    fn a_zero_interval_is_rejected() {
        let e = Pacing::new(Duration::ZERO).unwrap_err();
        assert!(e.contains("zero"), "{e}");
        assert_eq!(
            Pacing::new(Duration::from_nanos(1)).unwrap().hitch_limit(),
            Duration::from_nanos(1)
        );
    }

    #[test]
    fn the_hitch_limit_follows_the_requested_interval() {
        assert_eq!(sixteen().hitch_limit(), ms(24));
        assert_eq!(
            Pacing::new(ms(33)).unwrap().hitch_limit(),
            ms(49) + ms(1) / 2
        );
        // A 30 ms interval is a hitch for a 16 ms title, not for a 33 ms one.
        for (requested, hitches) in [(16, 1), (33, 0)] {
            let mut p = Pacing::new(ms(requested)).unwrap();
            let t = Instant::now();
            p.mark(t);
            p.mark(t + ms(30));
            assert_eq!(p.take().unwrap().hitches, hitches, "{requested} ms");
        }
        // Exactly at the limit is not a hitch; just past it is.
        assert_eq!(spread(vec![ms(24)], ms(24)).unwrap().hitches, 0);
        assert_eq!(spread(vec![ms(25)], ms(24)).unwrap().hitches, 1);
    }

    #[test]
    fn spread_of_even_and_hitching_frames() {
        let t0 = Instant::now();
        let mut p = sixteen();
        // 16 ms frames with one 50 ms and one 30 ms hitch, past a second.
        let mut at = t0;
        let mut out = None;
        assert_eq!(p.frame(at), None);
        for i in 0..70 {
            at += match i {
                10 => ms(50),
                20 => ms(30),
                _ => ms(16),
            };
            if let Some(s) = p.frame(at) {
                out.get_or_insert(s);
            }
        }
        let s = out.expect("a summary after a second");
        assert_eq!(s.p50, ms(16));
        assert_eq!(s.max, ms(50));
        assert_eq!(s.hitches, 2);
        // 1 s of frames is about 60 intervals: the 99th is the worst.
        assert!(s.frames >= 58 && s.frames <= 62, "{s:?}");
        assert_eq!(s.p99, ms(50));
        let line = s.to_string();
        assert!(
            line.contains("p50 16.0 p99 50.0 max 50.0, over 24.0 ms: 2"),
            "{line}"
        );
    }

    #[test]
    fn take_sums_up_marks() {
        let t = Instant::now();
        let mut p = sixteen();
        // Empty: nothing marked, then one mark and still no interval.
        assert_eq!(p.take(), None);
        for (i, d) in [0, 16, 33, 35, 52].into_iter().enumerate() {
            p.mark(t + ms(d));
            if i == 0 {
                assert_eq!(p.take(), None);
            }
        }
        let s = p.take().unwrap();
        assert_eq!((s.frames, s.max, s.p50), (4, ms(17), ms(16)));
        // Taken: the next take starts from the last mark.
        p.mark(t + ms(69));
        assert_eq!(p.take().unwrap().frames, 1);
        assert_eq!(p.take(), None);
    }

    #[test]
    fn a_single_frame_gives_no_summary() {
        let mut p = sixteen();
        let t = Instant::now();
        // Even a second later, one frame has no interval to sum up.
        assert_eq!(p.frame(t), None);
        assert_eq!(p.take(), None);
        // The second frame, past a second, sums up its one interval.
        let s = p.frame(t + SUMMARY_PERIOD).unwrap();
        assert_eq!(
            (s.frames, s.p50, s.p99, s.hitches),
            (1, SUMMARY_PERIOD, SUMMARY_PERIOD, 1)
        );
    }

    #[test]
    fn spread_ranks() {
        assert_eq!(spread(Vec::new(), ms(24)), None);
        let one = spread(vec![ms(40)], ms(24)).unwrap();
        assert_eq!(
            (one.p50, one.p99, one.max, one.hitches),
            (ms(40), ms(40), ms(40), 1)
        );
        // 1..=100 ms: the median is 50, the 99th 99; 76 are over 24 ms.
        let s = spread((1..=100).rev().map(ms).collect(), ms(24)).unwrap();
        assert_eq!(
            (s.p50, s.p99, s.max, s.hitches),
            (ms(50), ms(99), ms(100), 76)
        );
        // A clock that steps back counts as no time, not a panic.
        let t = Instant::now() + ms(100);
        let mut p = sixteen();
        p.frame(t);
        p.frame(t - ms(5));
        assert_eq!(p.gaps, [Duration::ZERO]);
    }
}
