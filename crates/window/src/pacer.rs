//! Deadline-based frame pacing: frames start one period apart with no
//! drift. If the host falls a whole frame behind, the schedule restarts
//! from now, so the title slows down rather than ever running fast.

use std::time::{Duration, Instant};

/// The longest frame period a [`Pacer`] takes. Titles run at 24 to 240 Hz;
/// the bound keeps every deadline far inside `Instant`'s range, so moving
/// one on can never overflow.
pub const MAX_PERIOD: Duration = Duration::from_secs(60 * 60);

/// A frame clock at a fixed rate.
#[derive(Clone, Debug)]
pub struct Pacer {
    period: Duration,
    next: Instant,
}

impl Pacer {
    /// A clock at `rate` frames a second whose first frame is due `now`.
    /// Fails on a rate that is not a positive number (zero, negative or not
    /// a number), so low its period is longer than [`MAX_PERIOD`], or so
    /// high it rounds to no time at all: a zero rate read from config is how
    /// a frame loop turns into a busy spin.
    pub fn new(rate: f64, now: Instant) -> Result<Pacer, String> {
        let period = Duration::try_from_secs_f64(1.0 / rate)
            .map_err(|e| format!("frame rate {rate}: {e}"))?;
        if period.is_zero() {
            return Err(format!("frame rate {rate} is too high to time"));
        }
        if period > MAX_PERIOD {
            return Err(format!(
                "frame rate {rate} is too low: a frame every {period:?}, over {MAX_PERIOD:?}"
            ));
        }
        Ok(Pacer { period, next: now })
    }

    /// The time between frames.
    pub fn period(&self) -> Duration {
        self.period
    }

    /// When the next frame is due.
    pub fn next(&self) -> Instant {
        self.next
    }

    /// True when a frame is due at `now`; the deadline then moves on.
    pub fn due(&mut self, now: Instant) -> bool {
        if now < self.next {
            return false;
        }
        self.next = if now - self.next >= self.period {
            now + self.period
        } else {
            self.next + self.period
        };
        true
    }

    /// Moves the next deadline to `next`, for a frame raised from another
    /// source (the display's vertical blank) that the clock should follow.
    pub fn defer(&mut self, next: Instant) {
        self.next = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pacer_keeps_time_and_never_rushes() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut p = Pacer::new(100.0, t0).unwrap(); // 10 ms frames
        assert_eq!(p.period(), ms(10));
        assert!(p.due(t0));
        assert!(!p.due(t0 + ms(9)));
        assert!(p.due(t0 + ms(13))); // a little late: schedule unchanged
        assert_eq!(p.next(), t0 + ms(20));
        assert!(p.due(t0 + ms(20)));
        assert!(p.due(t0 + ms(95))); // stalled: restart, no burst of catch-up frames
        assert!(!p.due(t0 + ms(100)));
        assert_eq!(p.next(), t0 + ms(105));
        // Exactly one period late still keeps no backlog.
        let mut p = Pacer::new(100.0, t0).unwrap();
        assert!(p.due(t0 + ms(10)));
        assert_eq!(p.next(), t0 + ms(20));
    }

    #[test]
    fn bad_rates_are_refused() {
        let t0 = Instant::now();
        for rate in [0.0, -60.0, f64::NAN, f64::INFINITY, 1e-300, 1e300] {
            assert!(Pacer::new(rate, t0).is_err(), "{rate}");
        }
        assert!(Pacer::new(59.94, t0).is_ok());
        // Periods that fit a Duration but not an Instant, or are merely
        // absurd for a title.
        for rate in [1e-19, 1.0 / (MAX_PERIOD.as_secs_f64() * 2.0)] {
            assert!(Pacer::new(rate, t0).is_err(), "{rate}");
        }
        let slowest = Pacer::new(1.0 / MAX_PERIOD.as_secs_f64(), t0).unwrap();
        assert!(slowest.period() <= MAX_PERIOD);
    }

    #[test]
    fn a_deferred_deadline_is_followed() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut p = Pacer::new(100.0, t0).unwrap();
        assert!(p.due(t0));
        p.defer(t0 + ms(14));
        assert!(!p.due(t0 + ms(10)));
        assert!(p.due(t0 + ms(14)));
        assert_eq!(p.next(), t0 + ms(24));
    }
}
