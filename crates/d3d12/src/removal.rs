//! A removed device, as recorded: why (the device's removed reason) and,
//! with DRED on, what the GPU was doing and which address it faulted at;
//! and what a present's result means. Pure data, tested headless.

use std::fmt;

/// `DXGI_ERROR_DEVICE_HUNG`: the GPU took too long on a command, or
/// faulted (a page fault or an engine exception is reported so too).
pub const DEVICE_HUNG: u32 = 0x887A_0006;
/// `DXGI_ERROR_DEVICE_REMOVED`: the GPU was unplugged or its driver
/// updated.
pub const DEVICE_REMOVED: u32 = 0x887A_0005;
/// `DXGI_ERROR_DEVICE_RESET`: a badly formed command reset the GPU.
pub const DEVICE_RESET: u32 = 0x887A_0007;
/// `DXGI_ERROR_DRIVER_INTERNAL_ERROR`: the driver failed.
pub const DRIVER_INTERNAL_ERROR: u32 = 0x887A_0020;
/// `DXGI_ERROR_INVALID_CALL`: the application made an invalid call.
pub const INVALID_CALL: u32 = 0x887A_0001;

/// `S_OK`.
const OK: u32 = 0;
/// `DXGI_STATUS_OCCLUDED`: the window cannot be seen (minimised, covered);
/// nothing was shown, and nothing is wrong.
pub const STATUS_OCCLUDED: u32 = 0x087A_0001;

/// What a present's result means for the presenter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentOutcome {
    /// The frame reached the screen.
    Shown,
    /// Nothing was shown, and nothing is wrong (occluded).
    Hidden,
    /// The device is gone: record why and rebuild everything on it.
    DeviceLost,
    /// Any other error.
    Failed,
}

/// What `Present`'s result (an `HRESULT`'s bits) means.
pub fn present_outcome(code: u32) -> PresentOutcome {
    match code {
        OK => PresentOutcome::Shown,
        STATUS_OCCLUDED => PresentOutcome::Hidden,
        DEVICE_HUNG | DEVICE_REMOVED | DEVICE_RESET | DRIVER_INTERNAL_ERROR => {
            PresentOutcome::DeviceLost
        }
        _ => PresentOutcome::Failed,
    }
}

/// What a removed reason code means, for the log.
pub fn reason_name(code: u32) -> &'static str {
    match code {
        DEVICE_HUNG => "device hung (a command ran too long, or the GPU faulted)",
        DEVICE_REMOVED => "device removed (unplugged or driver updated)",
        DEVICE_RESET => "device reset (a badly formed command)",
        DRIVER_INTERNAL_ERROR => "driver internal error",
        INVALID_CALL => "invalid call",
        _ => "unknown reason",
    }
}

/// A device removal, recorded once when it is first seen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Removal {
    /// The device's removed reason (an `HRESULT`'s bits).
    pub code: u32,
    /// Where it was seen (a present, a fence wait, the hang watch).
    pub seen_at: String,
    /// DRED's lines ([`breadcrumb_lines`], [`page_fault_lines`]); empty
    /// with DRED off.
    pub dred: Vec<String>,
}

impl fmt::Display for Removal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GPU device removed at {}: {:#010x} {}",
            self.seen_at,
            self.code,
            reason_name(self.code)
        )?;
        for line in &self.dred {
            write!(f, "\n  {line}")?;
        }
        Ok(())
    }
}

/// Most command lists, and most allocations of each kind, DRED's lines
/// name one by one.
pub const DRED_NODES_LOGGED: usize = 16;
/// Most nodes of one DRED list copied out, under the removal's lock: a
/// bound on the walk's time, and an end to a list that never ends.
pub const DRED_NODES_WALKED: usize = 4_096;
/// Operations named on each side of an unfinished list's next one.
pub const DRED_OPS_AROUND: usize = 8;
/// Operations a breadcrumb history keeps: a ring, the newest overwriting
/// the oldest (Microsoft's DRED documentation).
pub const BREADCRUMB_RING: u32 = 65_536;

/// One command list's breadcrumbs, copied out of DRED's output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Breadcrumbs {
    /// The list's debug name, if it has one.
    pub name: Option<String>,
    /// Operations recorded in the list.
    pub count: u32,
    /// Operations the GPU finished, in order.
    pub done: u32,
    /// The operations, as numbers: the ring of [`BREADCRUMB_RING`], so
    /// operation `i` is at `i % BREADCRUMB_RING`.
    pub history: Vec<u32>,
}

impl Breadcrumbs {
    /// The `i`th operation's name, if the ring still holds it.
    fn op(&self, i: u32, name: &dyn Fn(u32) -> String) -> String {
        let kept = i >= self.count.saturating_sub(BREADCRUMB_RING);
        let at = (i % BREADCRUMB_RING) as usize;
        match self.history.get(at).filter(|_| kept) {
            Some(&op) => name(op),
            None => "not kept".into(),
        }
    }
}

/// What DRED's breadcrumbs say, operations named by `name`: one line for
/// the lists the GPU finished, then for each other (at most
/// [`DRED_NODES_LOGGED`]) where it stopped, and the operations around
/// that, runs folded.
pub fn breadcrumb_lines(lists: &[Breadcrumbs], name: &dyn Fn(u32) -> String) -> Vec<String> {
    let (finished, unfinished): (Vec<_>, Vec<_>) = lists
        .iter()
        .enumerate()
        .partition(|(_, l)| l.done >= l.count);
    let mut out = vec![format!(
        "DRED: {} command lists finished, {} not",
        finished.len(),
        unfinished.len()
    )];
    for (k, list) in unfinished.iter().take(DRED_NODES_LOGGED) {
        let named = list
            .name
            .as_ref()
            .map_or(String::new(), |n| format!(" {n:?}"));
        let last = match list.done {
            0 => "none".to_string(),
            d => list.op(d - 1, name),
        };
        out.push(format!(
            "DRED: command list {k}{named}: finished {} of {} operations; last finished {last}; next {}",
            list.done,
            list.count,
            list.op(list.done, name)
        ));
        let oldest = list.count.saturating_sub(BREADCRUMB_RING);
        let from = list.done.saturating_sub(DRED_OPS_AROUND as u32).max(oldest);
        let to = list
            .done
            .saturating_add(DRED_OPS_AROUND as u32 + 1)
            .min(list.count);
        let ops: Vec<String> = (from..to).map(|i| list.op(i, name)).collect();
        out.push(format!(
            "DRED: command list {k}: operations {from} to {}: {}",
            to.saturating_sub(1),
            folded(&ops)
        ));
    }
    if let Some(more) = unfinished.len().checked_sub(DRED_NODES_LOGGED) {
        if more > 0 {
            out.push(format!(
                "DRED: {more} more unfinished command lists not named"
            ));
        }
    }
    out
}

/// The line saying a walk of DRED's list of `what` stopped at
/// [`DRED_NODES_WALKED`] nodes, so the counts above it are of those only;
/// `None` when `walked` is below it.
pub fn cut_walk_line(what: &str, walked: usize) -> Option<String> {
    (walked >= DRED_NODES_WALKED)
        .then(|| format!("DRED: only the first {walked} {what} read; the counts are of those"))
}

/// `ops` in order, each run of one operation folded: "3 x A, B".
fn folded(ops: &[String]) -> String {
    let mut runs: Vec<(usize, &str)> = Vec::new();
    for op in ops {
        match runs.last_mut() {
            Some((n, last)) if *last == op.as_str() => *n += 1,
            _ => runs.push((1, op)),
        }
    }
    let runs: Vec<String> = runs
        .into_iter()
        .map(|(n, op)| match n {
            1 => op.to_string(),
            n => format!("{n} x {op}"),
        })
        .collect();
    runs.join(", ")
}

/// One allocation of DRED's page fault output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allocation {
    /// What kind of object it is, named.
    pub kind: String,
    /// Its debug name, if it has one.
    pub name: Option<String>,
}

/// What DRED's page fault output says: no fault, or the faulting address
/// and the allocations, live and recently freed, that held it (at most
/// [`DRED_NODES_LOGGED`] of each). A fault no allocation held is said too.
pub fn page_fault_lines(address: u64, live: &[Allocation], freed: &[Allocation]) -> Vec<String> {
    if address == 0 {
        return vec!["DRED: no page fault reported".into()];
    }
    let mut out = vec![format!("DRED: page fault at {address:#x}")];
    if live.is_empty() && freed.is_empty() {
        out.push("DRED: no allocation, live or freed, held that address".into());
    }
    for (state, nodes) in [("live", live), ("freed", freed)] {
        for node in nodes.iter().take(DRED_NODES_LOGGED) {
            let named = node
                .name
                .as_ref()
                .map_or(String::new(), |n| format!(" {n:?}"));
            out.push(format!("DRED: {state} allocation: {}{named}", node.kind));
        }
        if nodes.len() > DRED_NODES_LOGGED {
            out.push(format!(
                "DRED: {} more {state} allocations not named",
                nodes.len() - DRED_NODES_LOGGED
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn present_results_sort_into_outcomes() {
        assert_eq!(present_outcome(0), PresentOutcome::Shown);
        assert_eq!(present_outcome(STATUS_OCCLUDED), PresentOutcome::Hidden);
        for lost in [
            DEVICE_HUNG,
            DEVICE_REMOVED,
            DEVICE_RESET,
            DRIVER_INTERNAL_ERROR,
        ] {
            assert_eq!(
                present_outcome(lost),
                PresentOutcome::DeviceLost,
                "{lost:#x}"
            );
        }
        assert_eq!(present_outcome(INVALID_CALL), PresentOutcome::Failed);
        // Another success code is not a shown frame.
        assert_eq!(present_outcome(1), PresentOutcome::Failed);
    }

    #[test]
    fn known_reasons_are_named_and_unknown_ones_kept_as_codes() {
        assert_eq!(
            reason_name(DEVICE_HUNG),
            "device hung (a command ran too long, or the GPU faulted)"
        );
        assert_eq!(reason_name(0x8000_4005), "unknown reason");
        let r = Removal {
            code: 0x8000_4005,
            seen_at: "present".into(),
            dred: vec!["breadcrumb: draw".into()],
        };
        assert_eq!(
            r.to_string(),
            "GPU device removed at present: 0x80004005 unknown reason\n  breadcrumb: draw"
        );
    }

    /// Names an operation as the test reads it: "op N".
    fn op(n: u32) -> String {
        format!("op {n}")
    }

    fn list(count: u32, done: u32, history: Vec<u32>) -> Breadcrumbs {
        Breadcrumbs {
            name: None,
            count,
            done,
            history,
        }
    }

    #[test]
    fn a_finished_list_is_counted_not_named() {
        assert_eq!(
            breadcrumb_lines(&[list(2, 2, vec![1, 2])], &op),
            ["DRED: 1 command lists finished, 0 not"]
        );
    }

    #[test]
    fn a_list_stopped_in_the_middle_names_its_last_and_next_operation_and_those_around() {
        let history: Vec<u32> = (0..20).collect();
        let lines = breadcrumb_lines(&[list(2, 2, vec![0, 0]), list(20, 10, history)], &op);
        assert_eq!(
            lines,
            [
                "DRED: 1 command lists finished, 1 not",
                "DRED: command list 1: finished 10 of 20 operations; last finished op 9; next op 10",
                "DRED: command list 1: operations 2 to 18: op 2, op 3, op 4, op 5, op 6, op 7, \
                 op 8, op 9, op 10, op 11, op 12, op 13, op 14, op 15, op 16, op 17, op 18",
            ]
        );
    }

    #[test]
    fn a_list_stopped_at_its_first_or_last_operation_stays_in_bounds() {
        let at_first = breadcrumb_lines(&[list(3, 0, vec![4, 4, 5])], &op);
        assert_eq!(
            at_first[1],
            "DRED: command list 0: finished 0 of 3 operations; last finished none; next op 4"
        );
        assert_eq!(
            at_first[2],
            "DRED: command list 0: operations 0 to 2: 2 x op 4, op 5"
        );
        let at_last = breadcrumb_lines(&[list(3, 2, vec![4, 4, 5])], &op);
        assert_eq!(
            at_last[1],
            "DRED: command list 0: finished 2 of 3 operations; last finished op 4; next op 5"
        );
        assert_eq!(
            at_last[2],
            "DRED: command list 0: operations 0 to 2: 2 x op 4, op 5"
        );
    }

    #[test]
    fn runs_of_one_operation_fold_and_an_unknown_one_keeps_its_number() {
        let names = |n: u32| match n {
            15 => "ResourceBarrier".to_string(),
            6 => "Dispatch".to_string(),
            n => format!("operation {n}"),
        };
        let lines = breadcrumb_lines(&[list(5, 4, vec![15, 15, 15, 6, 999])], &names);
        assert_eq!(
            lines[2],
            "DRED: command list 0: operations 0 to 4: 3 x ResourceBarrier, Dispatch, operation 999"
        );
    }

    #[test]
    fn a_history_longer_than_the_ring_is_read_modulo_it() {
        let count = BREADCRUMB_RING + 4;
        // Operation i is i % 7, at i % BREADCRUMB_RING: the ring's first four
        // slots hold the newest operations.
        let mut history = vec![0; BREADCRUMB_RING as usize];
        for i in 0..count {
            history[(i % BREADCRUMB_RING) as usize] = i % 7;
        }
        let done = BREADCRUMB_RING + 2;
        let lines = breadcrumb_lines(&[list(count, done, history)], &op);
        assert_eq!(
            lines[1],
            format!(
                "DRED: command list 0: finished {done} of {count} operations; last finished op {}; next op {}",
                (done - 1) % 7,
                done % 7
            )
        );
        // Operations overwritten in the ring are not named as others.
        let mut short = list(count, 1, vec![0; BREADCRUMB_RING as usize]);
        short.history[1] = 3;
        let lines = breadcrumb_lines(&[short.clone()], &op);
        assert!(
            lines[1].ends_with("last finished not kept; next not kept"),
            "{}",
            lines[1]
        );
        // The window around a stop starts at the oldest operation kept.
        short.done = 5;
        let lines = breadcrumb_lines(&[short], &op);
        assert!(
            lines[2].starts_with("DRED: command list 0: operations 4 to 13: "),
            "{}",
            lines[2]
        );
    }

    #[test]
    fn unfinished_lists_past_the_budget_are_counted() {
        let lists = vec![list(2, 1, vec![1, 2]); DRED_NODES_LOGGED + 3];
        let lines = breadcrumb_lines(&lists, &op);
        assert_eq!(lines.len(), 1 + 2 * DRED_NODES_LOGGED + 1);
        assert_eq!(
            lines.last().unwrap(),
            "DRED: 3 more unfinished command lists not named"
        );
    }

    #[test]
    fn a_page_fault_names_its_allocations_live_and_freed() {
        let node = |kind: &str, name: Option<&str>| Allocation {
            kind: kind.into(),
            name: name.map(Into::into),
        };
        assert_eq!(
            page_fault_lines(0, &[], &[]),
            ["DRED: no page fault reported"]
        );
        assert_eq!(
            page_fault_lines(0x1000, &[], &[]),
            [
                "DRED: page fault at 0x1000",
                "DRED: no allocation, live or freed, held that address",
            ]
        );
        assert_eq!(
            page_fault_lines(
                0x2000,
                &[node("resource", Some("ring"))],
                &[node("heap", None)]
            ),
            [
                "DRED: page fault at 0x2000",
                "DRED: live allocation: resource \"ring\"",
                "DRED: freed allocation: heap",
            ]
        );
        let many = vec![node("heap", None); DRED_NODES_LOGGED + 1];
        let lines = page_fault_lines(0x3000, &[], &many);
        assert_eq!(lines.len(), 1 + DRED_NODES_LOGGED + 1);
        assert_eq!(
            lines.last().unwrap(),
            "DRED: 1 more freed allocations not named"
        );
    }

    /// A walk that reached its bound says so; one below it says nothing.
    #[test]
    fn a_walk_cut_at_its_bound_is_said() {
        assert_eq!(cut_walk_line("command lists", DRED_NODES_WALKED - 1), None);
        assert_eq!(
            cut_walk_line("command lists", DRED_NODES_WALKED).unwrap(),
            format!("DRED: only the first {DRED_NODES_WALKED} command lists read; the counts are of those")
        );
    }
}
