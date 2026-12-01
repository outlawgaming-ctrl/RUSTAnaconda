//! Wall-clock time for run logs: logs count seconds from the start, and a
//! crash has to be matched to the system event log.

use std::time::{SystemTime, UNIX_EPOCH};

const SECONDS_PER_DAY: u64 = 86_400;
const SECONDS_PER_HOUR: u64 = 3_600;
const SECONDS_PER_MINUTE: u64 = 60;
/// Days from 0000-03-01 to 1970-01-01 in the proleptic Gregorian calendar.
const EPOCH_FROM_MARCH_ZERO: i64 = 719_468;
/// Days in a 400-year era.
const DAYS_PER_ERA: i64 = 146_097;

/// The wall-clock time now in UTC, as `2026-12-01 03:27:34 UTC`. A clock
/// set before 1970 reads as 1970.
pub fn utc_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    utc_text(secs)
}

/// `secs` since 1970 as a UTC date and time, from H. Hinnant's
/// civil-from-days. The constants inside are that algorithm's: years start
/// on 1 March so the leap day comes last, and months are 153 days per five.
pub fn utc_text(secs: u64) -> String {
    let (days, s) = ((secs / SECONDS_PER_DAY) as i64, secs % SECONDS_PER_DAY);
    let z = days + EPOCH_FROM_MARCH_ZERO;
    let era = z.div_euclid(DAYS_PER_ERA);
    let doe = z - era * DAYS_PER_ERA;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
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
    fn utc_now_has_the_shape() {
        let now = utc_now();
        assert_eq!(now.len(), "1970-01-01 00:00:00 UTC".len(), "{now}");
        assert!(now.ends_with(" UTC"), "{now}");
    }
}
