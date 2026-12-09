//! Span arithmetic for the queue's page mappings (docs/shader-draw-form.md
//! §12.4 step 60b): what is left of a view a span unmaps part of.

/// The parts of `view` (`[start, end)`) outside `span`: the one before it
/// and the one after it, each when not empty. A view cannot be cut, so an
/// unmap over part of it unmaps it whole and maps these again.
pub(super) fn trimmed(view: (u64, u64), span: (u64, u64)) -> [Option<(u64, u64)>; 2] {
    let (start, end) = view;
    let left = (start < span.0).then(|| (start, span.0.min(end)));
    let right = (span.1 < end).then(|| (span.1.max(start), end));
    [left, right]
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEW: (u64, u64) = (0x10_0000, 0x50_0000);

    #[test]
    fn a_span_over_part_of_a_view_leaves_what_is_outside_it() {
        // At the view's start, its end, its middle, all of it, past both.
        assert_eq!(
            trimmed(VIEW, (0x10_0000, 0x20_0000)),
            [None, Some((0x20_0000, 0x50_0000))]
        );
        assert_eq!(
            trimmed(VIEW, (0x40_0000, 0x50_0000)),
            [Some((0x10_0000, 0x40_0000)), None]
        );
        assert_eq!(
            trimmed(VIEW, (0x20_0000, 0x30_0000)),
            [Some((0x10_0000, 0x20_0000)), Some((0x30_0000, 0x50_0000))]
        );
        assert_eq!(trimmed(VIEW, VIEW), [None, None]);
        assert_eq!(trimmed(VIEW, (0, 0x60_0000)), [None, None]);
        // A span that starts before the view and ends inside it.
        assert_eq!(
            trimmed(VIEW, (0, 0x20_0000)),
            [None, Some((0x20_0000, 0x50_0000))]
        );
    }
}
