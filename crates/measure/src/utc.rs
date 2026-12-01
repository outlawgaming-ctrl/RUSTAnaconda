//! Wall-clock time for run logs: logs count seconds from the start, and a
//! crash has to be matched to the system event log.

use std::time::{SystemTime, UNIX_EPOCH};

const SECONDS_PER_DAY: u64 = 86_400;
const SECONDS_PER_HOUR: u64 = 3_600;
const SECONDS_PER_MINUTE: u64 = 60;
/// Days from 0000-03-01 to 1970-01-01 in the proleptic Gregorian calendar.
const EPOCH_FROM_MARCH_ZERO: i64 = 719_468;
/// Days in a common year.
const DAYS_PER_YEAR: i64 = 365;
/// Years in a 400-year era, the period after which the calendar repeats.
const YEARS_PER_ERA: i64 = 400;
/// A leap year every this many years ...
const LEAP_EVERY: i64 = 4;
/// ... except every this many, unless also a multiple of [`YEARS_PER_ERA`].
const NO_LEAP_EVERY: i64 = 100;
/// Days in four years, with their one leap day.
const DAYS_PER_4_YEARS: i64 = LEAP_EVERY * DAYS_PER_YEAR + 1;
/// Days in a century that does not end an era: 24 leap days.
const DAYS_PER_CENTURY: i64 = NO_LEAP_EVERY * DAYS_PER_YEAR + NO_LEAP_EVERY / LEAP_EVERY - 1;
/// Days in a 400-year era: 97 leap days.
const DAYS_PER_ERA: i64 =
    YEARS_PER_ERA * DAYS_PER_YEAR + YEARS_PER_ERA / LEAP_EVERY - YEARS_PER_ERA / NO_LEAP_EVERY + 1;
/// Months from March run 31, 30, 31, 30, 31 days: 153 days per five, the
/// whole year but February following that pattern.
const MONTHS_PER_CYCLE: i64 = 5;
const DAYS_PER_MONTH_CYCLE: i64 = 153;
/// Rounds the month-from-day division so each month starts on its day.
const MONTH_ROUNDING: i64 = 2;
/// The year starts on 1 March: month index 0 is March, 10 is January.
const MARCH: i64 = 3;
const JANUARY_INDEX: i64 = 10;
const MONTHS_PER_YEAR: i64 = 12;
/// The last month that belongs to the next calendar year.
const FEBRUARY: i64 = 2;

/// The wall-clock time now in UTC, as `2026-12-01 03:27:34 UTC`. A clock
/// set before 1970 reads as 1970.
pub fn utc_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    utc_text(secs)
}

/// `secs` since 1970 as a UTC date and time, from H. Hinnant's
/// civil-from-days: years start on 1 March so the leap day comes last.
pub fn utc_text(secs: u64) -> String {
    let (days, s) = ((secs / SECONDS_PER_DAY) as i64, secs % SECONDS_PER_DAY);
    let z = days + EPOCH_FROM_MARCH_ZERO;
    let era = z.div_euclid(DAYS_PER_ERA);
    let doe = z - era * DAYS_PER_ERA;
    // Takes out the leap days so far (one per 4 years, none per century,
    // one per era) so every year of the era counts 365 days.
    let yoe = (doe - doe / (DAYS_PER_4_YEARS - 1) + doe / DAYS_PER_CENTURY
        - doe / (DAYS_PER_ERA - 1))
        / DAYS_PER_YEAR;
    let doy = doe - (DAYS_PER_YEAR * yoe + yoe / LEAP_EVERY - yoe / NO_LEAP_EVERY);
    let mp = (MONTHS_PER_CYCLE * doy + MONTH_ROUNDING) / DAYS_PER_MONTH_CYCLE;
    let d = doy - (DAYS_PER_MONTH_CYCLE * mp + MONTH_ROUNDING) / MONTHS_PER_CYCLE + 1;
    let m = if mp < JANUARY_INDEX {
        mp + MARCH
    } else {
        mp + MARCH - MONTHS_PER_YEAR
    };
    let y = yoe + era * YEARS_PER_ERA + i64::from(m <= FEBRUARY);
    format!(
        "{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02} UTC",
        s / SECONDS_PER_HOUR,
        s / SECONDS_PER_MINUTE % SECONDS_PER_MINUTE,
        s % SECONDS_PER_MINUTE
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_text_is_the_calendar_date() {
        assert_eq!(utc_text(0), "1970-01-01 00:00:00 UTC");
        // A leap day, and the end of a century year that is not one.
        assert_eq!(utc_text(951_782_400), "2000-02-29 00:00:00 UTC");
        assert_eq!(utc_text(4_107_542_399), "2100-02-28 23:59:59 UTC");
        assert_eq!(utc_text(1_796_095_654), "2026-12-01 03:27:34 UTC");
        // The last second of a year rolls into the next.
        assert_eq!(utc_text(946_684_799), "1999-12-31 23:59:59 UTC");
        assert_eq!(utc_text(946_684_800), "2000-01-01 00:00:00 UTC");
    }

    #[test]
    fn the_named_constants_are_the_calendar_s() {
        assert_eq!(DAYS_PER_4_YEARS, 1_461);
        assert_eq!(DAYS_PER_CENTURY, 36_524);
        assert_eq!(DAYS_PER_ERA, 146_097);
    }

    #[test]
    fn utc_now_has_the_shape() {
        let now = utc_now();
        assert_eq!(now.len(), "1970-01-01 00:00:00 UTC".len(), "{now}");
        assert!(now.ends_with(" UTC"), "{now}");
    }
}
