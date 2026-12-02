use super::*;

/// A type-3 header for `opcode` with a `body`-dword body.
fn header(opcode: u8, body: usize) -> u32 {
    3 << 30 | ((body as u32 - 1) << 16) | u32::from(opcode) << 8
}

fn all(words: &[u32]) -> Result<Vec<(usize, Packet<'_>)>, Pm4Error> {
    Packets::new(words).collect()
}

fn wait(function: u32, reference: u32, mask: u32) -> WaitRegMem {
    let words = [
        header(OP_WAIT_REG_MEM, 6),
        0x10 | function,
        0x1000_0003,
        0x1,
        reference,
        mask,
        0xa,
    ];
    match all(&words).unwrap()[0].1 {
        Packet::Wait(w) => w,
        ref p => panic!("{p:?}"),
    }
}

#[test]
fn a_stream_is_walked_by_each_packet_s_length() {
    let words = [
        header(OP_SET_SH_REG, 3),
        0x8,
        7,
        9,
        2 << 30, // type-2 filler
        header(OP_NOP, 2),
        0xdead,
        0xbeef,
        header(0x2d, 2), // a draw, not decoded yet
        4,
        2,
    ];
    let packets = all(&words).unwrap();
    assert_eq!(
        packets,
        [
            (
                0,
                Packet::SetRegisters {
                    first: SH_REG_BASE + 0x20,
                    values: &[7, 9]
                }
            ),
            (4, Packet::Nop),
            (5, Packet::Nop),
            (
                8,
                Packet::Other {
                    opcode: 0x2d,
                    body: &[4, 2]
                }
            ),
        ]
    );
}

#[test]
fn each_register_space_has_its_base() {
    for (opcode, base) in [
        (OP_SET_CONFIG_REG, CONFIG_REG_BASE),
        (OP_SET_CONTEXT_REG, CONTEXT_REG_BASE),
        (OP_SET_SH_REG, SH_REG_BASE),
        (OP_SET_UCONFIG_REG, UCONFIG_REG_BASE),
    ] {
        let words = [header(opcode, 2), 1, 5];
        let (_, p) = all(&words).unwrap().remove(0);
        assert_eq!(
            p,
            Packet::SetRegisters {
                first: base + 4,
                values: &[5]
            }
        );
    }
    // Type 0 writes from a dword register offset.
    let words = [0x0001_2000, 1, 2];
    let (_, p) = all(&words).unwrap().remove(0);
    assert_eq!(
        p,
        Packet::SetRegisters {
            first: 0x8000,
            values: &[1, 2]
        }
    );
}

#[test]
fn a_memory_wait_decodes_its_address_and_values() {
    let w = wait(3, 5, 0xff);
    assert_eq!(w.poll, Poll::Memory(0x1_1000_0000));
    assert_eq!((w.compare, w.reference, w.mask), (Compare::Equal, 5, 0xff));
    let words = [header(OP_WAIT_REG_MEM, 6), 0x3, 0x2000, 0, 1, !0, 0xa];
    let Packet::Wait(r) = all(&words).unwrap()[0].1 else {
        panic!()
    };
    assert_eq!(r.poll, Poll::Register(0x8000));
}

#[test]
fn each_comparison_is_exact_after_the_mask() {
    // Masked value 0x05 against reference 5.
    let value = 0x1205;
    let met: Vec<bool> = (0..7).map(|f| wait(f, 5, 0xff).met(value)).collect();
    assert_eq!(met, [true, false, true, true, false, true, false]);
    assert!(wait(1, 6, 0xff).met(value));
    assert!(wait(6, 4, 0xff).met(value));
    // Unmasked, the same value is greater.
    assert!(wait(6, 5, !0).met(value));
}

#[test]
fn the_reserved_comparison_is_an_error_not_met() {
    let words = [header(OP_WAIT_REG_MEM, 6), 0x17, 0, 0, 0, 0, 0];
    assert_eq!(
        all(&words),
        Err(Pm4Error::Reserved {
            at: 0,
            opcode: OP_WAIT_REG_MEM,
            field: "compare function",
            value: 7
        })
    );
}

#[test]
fn a_release_writes_its_fence_value() {
    let release = |select: u32| {
        let words = [
            header(OP_RELEASE_MEM, 7),
            0x14,
            select << 29,
            0x2000_0001,
            0x2,
            0x1111,
            0x2222,
            0,
        ];
        all(&words).map(|p| match p[0].1 {
            Packet::Release(r) => r,
            ref p => panic!("{p:?}"),
        })
    };
    let at = |data| ReleaseMem {
        event: 0x14,
        address: 0x2_2000_0000,
        data,
    };
    assert_eq!(release(0), Ok(at(ReleaseData::None)));
    assert_eq!(release(1), Ok(at(ReleaseData::Value32(0x1111))));
    assert_eq!(release(2), Ok(at(ReleaseData::Value64(0x2222_0000_1111))));
    assert!(matches!(
        release(3),
        Err(Pm4Error::Reserved {
            field: "data select",
            ..
        })
    ));
}

#[test]
fn an_indirect_buffer_names_its_commands() {
    let words = [header(OP_INDIRECT_BUFFER, 3), 0x4000_0000, 0x7, 0x0080_0100];
    assert_eq!(
        all(&words).unwrap()[0].1,
        Packet::IndirectBuffer {
            address: 0x7_4000_0000,
            dwords: 0x100
        }
    );
}

#[test]
fn malformed_packets_stop_the_walk() {
    // A body past the end.
    let words = [header(OP_NOP, 4), 0];
    assert_eq!(all(&words), Err(Pm4Error::Truncated { at: 0, needs: 5 }));
    // A type-1 header after a good packet: the good one comes first.
    let words = [2 << 30, 1 << 30];
    let mut packets = Packets::new(&words);
    assert_eq!(packets.next(), Some(Ok((0, Packet::Nop))));
    assert_eq!(
        packets.next(),
        Some(Err(Pm4Error::Type1 {
            at: 1,
            header: 1 << 30
        }))
    );
    assert_eq!(packets.next(), None);
    // A wait too short for its fields.
    let words = [header(OP_WAIT_REG_MEM, 2), 0, 0];
    assert_eq!(
        all(&words),
        Err(Pm4Error::Short {
            at: 0,
            opcode: OP_WAIT_REG_MEM,
            dwords: 2
        })
    );
}
