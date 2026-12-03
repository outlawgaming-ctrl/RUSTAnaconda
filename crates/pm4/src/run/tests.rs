use super::*;
use crate::{
    OP_INDIRECT_BUFFER, OP_NOP, OP_RELEASE_MEM, OP_SET_SH_REG, OP_WAIT_REG_MEM, SH_REG_BASE,
};
use std::cell::RefCell;
use std::collections::HashMap;

/// A queue that records what it was asked to do, over a few dwords of
/// memory and some indirect buffers.
#[derive(Default)]
struct Fake {
    calls: RefCell<Vec<String>>,
    memory: HashMap<u64, u32>,
    buffers: HashMap<u64, Vec<u32>>,
}

impl Target for Fake {
    fn signal(&self, fence: FenceId, value: u64) -> Result<(), String> {
        self.calls
            .borrow_mut()
            .push(format!("signal {} {value}", fence.0));
        Ok(())
    }
    fn gpu_wait(&self, fence: FenceId, value: u64) -> Result<(), String> {
        self.calls
            .borrow_mut()
            .push(format!("gpu wait {} {value}", fence.0));
        Ok(())
    }
    fn cpu_wait(&self, writer: Option<FenceId>, met: &dyn Fn() -> bool) -> Result<(), String> {
        let writer = writer.map(|f| f.0);
        self.calls
            .borrow_mut()
            .push(format!("cpu wait {writer:?} {}", met()));
        Ok(())
    }
    fn read(&self, address: u64) -> u32 {
        self.memory.get(&address).copied().unwrap_or(0)
    }
    fn commands(&self, address: u64, dwords: u32) -> Result<Vec<u32>, String> {
        let b = self.buffers.get(&address).ok_or("no buffer there")?;
        assert_eq!(b.len(), dwords as usize);
        Ok(b.clone())
    }
}

fn header(opcode: u8, body: usize) -> u32 {
    3 << 30 | ((body as u32 - 1) << 16) | u32::from(opcode) << 8
}

const FENCE_AT: u64 = 0x1_0000_0000;

fn release(value: u32) -> [u32; 8] {
    let low = FENCE_AT as u32;
    [
        header(OP_RELEASE_MEM, 7),
        0x14,
        1 << 29,
        low,
        1,
        value,
        0,
        0,
    ]
}

fn wait_memory(function: u32, reference: u32) -> [u32; 7] {
    let low = FENCE_AT as u32;
    [
        header(OP_WAIT_REG_MEM, 6),
        0x10 | function,
        low,
        1,
        reference,
        !0,
        0xa,
    ]
}

fn calls(fake: &Fake) -> Vec<String> {
    fake.calls.borrow().clone()
}

#[test]
fn releases_signal_and_waits_go_where_they_are_planned() {
    let mut fake = Fake::default();
    fake.memory.insert(FENCE_AT, 1);
    let mut words = Vec::new();
    words.extend(release(1));
    words.extend(wait_memory(5, 2)); // >= 2: the fence
    words.extend(wait_memory(3, 1)); // == 1: the CPU, woken by the fence
    words.extend(wait_memory(0, 9)); // always: nothing
    Executor::default().run(&words, &fake).unwrap();
    assert_eq!(
        calls(&fake),
        ["signal 0 1", "gpu wait 0 2", "cpu wait Some(0) true"]
    );
}

#[test]
fn register_writes_are_kept_and_register_waits_checked_against_them() {
    let fake = Fake::default();
    let mut e = Executor::default();
    let set = [header(OP_SET_SH_REG, 3), 0x2, 7, 8];
    e.run(&set, &fake).unwrap();
    assert_eq!(e.register(SH_REG_BASE + 8), Some(7));
    assert_eq!(e.register(SH_REG_BASE + 12), Some(8));
    let wait = |reference| {
        [
            header(OP_WAIT_REG_MEM, 6),
            0x3,
            (SH_REG_BASE + 8) / 4,
            0,
            reference,
            !0,
            0,
        ]
    };
    e.run(&wait(7), &fake).unwrap();
    let never = e.run(&wait(6), &fake).unwrap_err();
    assert!(never.contains("would never end"), "{never}");
}

#[test]
fn indirect_buffers_run_in_place_to_their_depth() {
    let mut fake = Fake::default();
    let inner = 0x2000_0000;
    let call = |address: u64, dwords: u32| {
        [
            header(OP_INDIRECT_BUFFER, 3),
            address as u32,
            (address >> 32) as u32,
            dwords,
        ]
    };
    fake.buffers.insert(inner, release(4).to_vec());
    Executor::default().run(&call(inner, 8), &fake).unwrap();
    assert_eq!(calls(&fake), ["signal 0 4"]);
    // A buffer that calls itself is stopped at the depth, not followed.
    let looping = 0x3000_0000;
    fake.buffers.insert(looping, call(looping, 4).to_vec());
    let deep = Executor::default()
        .run(&call(looping, 4), &fake)
        .unwrap_err();
    assert!(deep.contains("nest past"), "{deep}");
}

#[test]
fn a_packet_not_translated_stops_the_buffer() {
    let fake = Fake::default();
    let words = [header(0x2d, 2), 4, 2, header(OP_NOP, 1), 0];
    let e = Executor::default().run(&words, &fake).unwrap_err();
    assert_eq!(e, "dword 0: packet 0x2d is not translated yet");
}
