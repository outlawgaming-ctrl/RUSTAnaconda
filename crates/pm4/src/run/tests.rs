use super::*;
use crate::{
    OP_DRAW_INDEX_2, OP_DRAW_INDEX_AUTO, OP_DRAW_INDEX_OFFSET_2, OP_INDEX_BASE, OP_INDEX_TYPE,
    OP_INDIRECT_BUFFER, OP_NOP, OP_NUM_INSTANCES, OP_RELEASE_MEM, OP_SET_SH_REG,
    OP_SET_UCONFIG_REG, OP_WAIT_REG_MEM, PRIMITIVE_TYPE, SH_REG_BASE, UCONFIG_REG_BASE,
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
    let words = [header(0x15, 2), 4, 2, header(OP_NOP, 1), 0];
    let e = Executor::default().run(&words, &fake).unwrap_err();
    assert_eq!(e, "dword 0: packet 0x15 is not translated yet");
    // A queue that draws nothing refuses a draw.
    let words = [
        header(OP_NUM_INSTANCES, 1),
        1,
        header(OP_DRAW_INDEX_AUTO, 2),
        3,
        2,
    ];
    let e = Executor::default().run(&words, &fake).unwrap_err();
    assert_eq!(e, "dword 2: draws are not translated yet");
}

/// A draw as recorded: count, instances, indices, primitive type.
type Drawn = (u32, u32, Option<IndexBuffer>, Option<u32>);

/// A queue that draws, recording each draw.
#[derive(Default)]
struct Drawing {
    fake: Fake,
    draws: RefCell<Vec<Drawn>>,
}

impl Target for Drawing {
    fn signal(&self, fence: FenceId, value: u64) -> Result<(), String> {
        self.fake.signal(fence, value)
    }
    fn gpu_wait(&self, fence: FenceId, value: u64) -> Result<(), String> {
        self.fake.gpu_wait(fence, value)
    }
    fn cpu_wait(&self, writer: Option<FenceId>, met: &dyn Fn() -> bool) -> Result<(), String> {
        self.fake.cpu_wait(writer, met)
    }
    fn read(&self, address: u64) -> u32 {
        self.fake.read(address)
    }
    fn commands(&self, address: u64, dwords: u32) -> Result<Vec<u32>, String> {
        self.fake.commands(address, dwords)
    }
    fn draw(&self, draw: &DrawCall<'_>) -> Result<(), String> {
        let primitive = draw.registers.get(&PRIMITIVE_TYPE).copied();
        let row = (draw.count, draw.instances, draw.indices, primitive);
        self.draws.borrow_mut().push(row);
        Ok(())
    }
}

#[test]
fn draws_run_with_the_index_and_instance_state_set_before_them() {
    let drawing = Drawing::default();
    let triangles = 4;
    let primitive = (PRIMITIVE_TYPE - UCONFIG_REG_BASE) / 4;
    let words = [
        header(OP_SET_UCONFIG_REG, 2),
        primitive,
        triangles,
        header(OP_NUM_INSTANCES, 1),
        2,
        header(OP_DRAW_INDEX_AUTO, 2),
        3,
        2,
        header(OP_INDEX_TYPE, 1),
        1,
        header(OP_DRAW_INDEX_2, 5),
        30,
        0x4000,
        0,
        6,
        0,
        header(OP_INDEX_BASE, 2),
        0x8000,
        0,
        header(OP_DRAW_INDEX_OFFSET_2, 4),
        30,
        10,
        6,
        0,
    ];
    let mut executor = Executor::default();
    executor.run(&words, &drawing).unwrap();
    let u32s = |address, len| IndexBuffer {
        address,
        kind: IndexType::U32,
        len,
    };
    assert_eq!(
        *drawing.draws.borrow(),
        [
            (3, 2, None, Some(triangles)),
            (6, 2, Some(u32s(0x4000, 30)), Some(triangles)),
            // Ten 4-byte indices in, with twenty of the thirty left.
            (6, 2, Some(u32s(0x8028, 20)), Some(triangles)),
        ]
    );
}

#[test]
fn a_draw_before_its_state_is_set_is_refused() {
    let drawing = Drawing::default();
    let refused = |words: &[u32]| Executor::default().run(words, &drawing).unwrap_err();
    let auto = [header(OP_DRAW_INDEX_AUTO, 2), 3, 2];
    assert_eq!(refused(&auto), "dword 0: a draw with no instance count set");
    let indexed = [
        header(OP_NUM_INSTANCES, 1),
        1,
        header(OP_DRAW_INDEX_2, 5),
        3,
        0,
        0,
        3,
        0,
    ];
    assert_eq!(
        refused(&indexed),
        "dword 2: an indexed draw with no index type set"
    );
    let offset = [
        header(OP_INDEX_TYPE, 1),
        0,
        header(OP_DRAW_INDEX_OFFSET_2, 4),
        3,
        0,
        3,
        0,
    ];
    assert_eq!(
        refused(&offset),
        "dword 2: an offset draw with no index base set"
    );
    assert!(drawing.draws.borrow().is_empty());
}
