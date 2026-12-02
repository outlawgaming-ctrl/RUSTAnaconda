//! Which waits the GPU can do on a fence (design §3, decision on
//! memory-value waits). Each address a `RELEASE_MEM` writes a value to is a
//! fence; a wait on it that a fence expresses is a GPU wait, and every other
//! wait is the CPU's.

use crate::{Compare, Poll, ReleaseData, ReleaseMem, WaitRegMem};
use std::collections::BTreeMap;

/// A fence, by the order its address was first released to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FenceId(pub usize);

/// What one address's releases have been.
#[derive(Clone, Copy, Debug)]
struct Fence {
    id: FenceId,
    last: u64,
    /// Whether every value so far rose and fits the 32 bits a wait compares:
    /// only then is "memory at least N" the same as "fence at least N".
    exact: bool,
}

/// How a wait is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitPlan {
    /// Met already: the comparison is `Always`.
    Met,
    /// A GPU queue wait until the fence reaches `value`.
    Gpu { fence: FenceId, value: u64 },
    /// The CPU holds the queue until the memory meets the wait.
    Cpu,
}

/// The run's fences, by the address they stand for.
#[derive(Debug, Default)]
pub struct Fences {
    by_address: BTreeMap<u64, Fence>,
}

impl Fences {
    /// Records a release: the fence to signal and the value, or `None`
    /// when it writes nothing.
    // shortcut: a CPU write by the title to a fence address is not seen, so
    // a fence wait could pass on a value the title lowered; watch fence
    // pages (§2.2) once a title is seen to write them.
    pub fn release(&mut self, release: &ReleaseMem) -> Option<(FenceId, u64)> {
        let value = match release.data {
            ReleaseData::None => return None,
            ReleaseData::Value32(v) => u64::from(v),
            ReleaseData::Value64(v) => v,
        };
        let next = FenceId(self.by_address.len());
        let fence = self.by_address.entry(release.address).or_insert(Fence {
            id: next,
            last: 0,
            exact: true,
        });
        fence.exact &= value >= fence.last && value <= u64::from(u32::MAX);
        fence.last = value;
        Some((fence.id, value))
    }

    /// The fence that stands for `address`, once a release wrote to it:
    /// what wakes a CPU wait on that address.
    pub fn fence_at(&self, address: u64) -> Option<FenceId> {
        self.by_address.get(&address).map(|f| f.id)
    }

    /// How `wait` is done, given the releases recorded so far.
    pub fn plan(&self, wait: &WaitRegMem) -> WaitPlan {
        if wait.compare == Compare::Always {
            return WaitPlan::Met;
        }
        let Poll::Memory(address) = wait.poll else {
            return WaitPlan::Cpu;
        };
        let fence = match self.by_address.get(&address) {
            Some(f) if f.exact && wait.mask == u32::MAX => f,
            _ => return WaitPlan::Cpu,
        };
        let reference = u64::from(wait.reference);
        let value = match wait.compare {
            Compare::GreaterEqual => reference,
            Compare::Greater => reference + 1,
            _ => return WaitPlan::Cpu,
        };
        WaitPlan::Gpu {
            fence: fence.id,
            value,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: u64 = 0x1_0000_0000;

    fn release(fences: &mut Fences, address: u64, data: ReleaseData) -> Option<(FenceId, u64)> {
        fences.release(&ReleaseMem {
            event: 0x14,
            address,
            data,
        })
    }

    fn wait(compare: Compare, reference: u32, mask: u32) -> WaitRegMem {
        WaitRegMem {
            poll: Poll::Memory(AT),
            compare,
            reference,
            mask,
        }
    }

    #[test]
    fn each_released_address_is_its_own_fence() {
        let mut f = Fences::default();
        assert_eq!(
            release(&mut f, AT, ReleaseData::Value32(1)),
            Some((FenceId(0), 1))
        );
        assert_eq!(
            release(&mut f, AT + 8, ReleaseData::Value64(5)),
            Some((FenceId(1), 5))
        );
        assert_eq!(
            release(&mut f, AT, ReleaseData::Value32(2)),
            Some((FenceId(0), 2))
        );
        assert_eq!(release(&mut f, AT, ReleaseData::None), None);
        assert_eq!(f.fence_at(AT + 8), Some(FenceId(1)));
        assert_eq!(f.fence_at(AT + 4), None);
    }

    #[test]
    fn at_least_and_above_on_a_rising_fence_are_gpu_waits() {
        let mut f = Fences::default();
        release(&mut f, AT, ReleaseData::Value32(1));
        let gpu = |value| WaitPlan::Gpu {
            fence: FenceId(0),
            value,
        };
        assert_eq!(f.plan(&wait(Compare::GreaterEqual, 3, !0)), gpu(3));
        assert_eq!(f.plan(&wait(Compare::Greater, 3, !0)), gpu(4));
        assert_eq!(f.plan(&wait(Compare::Always, 3, 0)), WaitPlan::Met);
    }

    #[test]
    fn anything_a_fence_cannot_express_is_the_cpu_s() {
        let mut f = Fences::default();
        // No release to that address yet.
        assert_eq!(f.plan(&wait(Compare::GreaterEqual, 1, !0)), WaitPlan::Cpu);
        release(&mut f, AT, ReleaseData::Value32(1));
        // Other comparisons, and part of the value.
        assert_eq!(f.plan(&wait(Compare::Equal, 1, !0)), WaitPlan::Cpu);
        assert_eq!(f.plan(&wait(Compare::Less, 1, !0)), WaitPlan::Cpu);
        assert_eq!(f.plan(&wait(Compare::GreaterEqual, 1, 0xff)), WaitPlan::Cpu);
        // A register.
        let register = WaitRegMem {
            poll: Poll::Register(0x8000),
            ..wait(Compare::GreaterEqual, 1, !0)
        };
        assert_eq!(f.plan(&register), WaitPlan::Cpu);
    }

    #[test]
    fn a_falling_or_wide_value_makes_its_fence_the_cpu_s() {
        let mut f = Fences::default();
        release(&mut f, AT, ReleaseData::Value32(5));
        release(&mut f, AT, ReleaseData::Value32(2));
        assert_eq!(f.plan(&wait(Compare::GreaterEqual, 3, !0)), WaitPlan::Cpu);
        // A wait compares 32 bits; a fence past them is no longer the same.
        let mut f = Fences::default();
        release(&mut f, AT, ReleaseData::Value64(1 << 32));
        assert_eq!(f.plan(&wait(Compare::GreaterEqual, 0, !0)), WaitPlan::Cpu);
    }
}
