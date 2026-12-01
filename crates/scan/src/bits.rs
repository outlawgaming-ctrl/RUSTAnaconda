//! A fixed-length bitmap: one bit per byte of code, so a 100 MB code
//! section costs 12.5 MB per map instead of 100 MB of bools.

use std::ops::Range;

const WORD_BITS: usize = u64::BITS as usize;

/// One bit per index in `0..len`, all clear at the start.
pub(crate) struct Bits {
    words: Vec<u64>,
    len: usize,
}

impl Bits {
    /// `len` clear bits.
    pub fn new(len: usize) -> Bits {
        Bits {
            words: vec![0; len.div_ceil(WORD_BITS)],
            len,
        }
    }

    /// Whether bit `i` is set; bits past the end read as clear.
    pub fn get(&self, i: usize) -> bool {
        i < self.len && self.words[i / WORD_BITS] & (1 << (i % WORD_BITS)) != 0
    }

    /// Sets bit `i` and says whether it was clear. Bits past the end are
    /// not stored and report `false`.
    pub fn set(&mut self, i: usize) -> bool {
        if i >= self.len {
            return false;
        }
        let word = &mut self.words[i / WORD_BITS];
        let mask = 1 << (i % WORD_BITS);
        let was_clear = *word & mask == 0;
        *word |= mask;
        was_clear
    }

    /// Set bits in `range`, clamped to the map.
    pub fn count(&self, range: Range<usize>) -> u64 {
        let (start, end) = (range.start.min(self.len), range.end.min(self.len));
        if start >= end {
            return 0;
        }
        let (first, last) = (start / WORD_BITS, (end - 1) / WORD_BITS);
        let mut total = 0u64;
        for (w, &bits) in self.words.iter().enumerate().take(last + 1).skip(first) {
            let mut word = bits;
            if w == first {
                word &= u64::MAX << (start % WORD_BITS);
            }
            if w == last {
                let used = end - last * WORD_BITS;
                if used < WORD_BITS {
                    word &= (1u64 << used) - 1;
                }
            }
            total += u64::from(word.count_ones());
        }
        total
    }

    /// The first clear bit in `from..end`, or `end` when all are set.
    pub fn next_clear(&self, from: usize, end: usize) -> usize {
        let end = end.min(self.len);
        let mut i = from;
        while i < end {
            let word = self.words[i / WORD_BITS] >> (i % WORD_BITS);
            // Bits shifted in from above the word are 0, so a set run that
            // reaches the word's end stops counting at the word boundary.
            let ones = word.trailing_ones() as usize;
            let in_word = WORD_BITS - i % WORD_BITS;
            if ones < in_word {
                return (i + ones).min(end);
            }
            i += in_word;
        }
        end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_get_and_report_new_bits() {
        let mut b = Bits::new(130);
        assert!(!b.get(129));
        assert!(b.set(129));
        assert!(!b.set(129), "already set");
        assert!(b.get(129));
        // Past the end: not stored, never set.
        assert!(!b.set(130));
        assert!(!b.get(130));
    }

    #[test]
    fn count_handles_partial_words_and_clamps() {
        let mut b = Bits::new(200);
        for i in [0, 1, 63, 64, 65, 127, 128, 199] {
            b.set(i);
        }
        assert_eq!(b.count(0..200), 8);
        assert_eq!(b.count(1..64), 2);
        assert_eq!(b.count(63..65), 2);
        assert_eq!(b.count(64..64), 0);
        assert_eq!(b.count(128..129), 1);
        assert_eq!(b.count(190..400), 1, "clamped to the map");
        assert_eq!(b.count(300..400), 0);
    }

    #[test]
    fn next_clear_skips_set_runs() {
        let mut b = Bits::new(200);
        for i in 3..140 {
            b.set(i);
        }
        assert_eq!(b.next_clear(0, 200), 0);
        assert_eq!(b.next_clear(3, 200), 140);
        assert_eq!(b.next_clear(64, 200), 140);
        assert_eq!(b.next_clear(3, 100), 100, "stops at end");
        for i in 140..200 {
            b.set(i);
        }
        assert_eq!(b.next_clear(150, 200), 200);
        assert_eq!(b.next_clear(150, 500), 200, "end clamped to the map");
    }
}
