//! Records and signatures built here from named fields: no game bytes
//! (DATA-RULES.md).

use super::*;
use crate::container::{Evidence, VGPRS_AT};

/// The VGPR count of the test shaders: room for three entries.
const VGPRS: u16 = 20;
/// The used masks of the test inputs: three, four and two components.
const XYZ: u8 = 0x7;
const XYZW: u8 = 0xf;
const XY: u8 = 0x3;

/// An entry's five bytes, each named.
#[derive(Clone, Copy)]
struct Raw {
    tag: u8,
    register: u8,
    used: u8,
    first_vgpr: u8,
    last: u8,
}

/// Entry `entry` in the shape every record seen has: input `register`,
/// components `used`.
fn raw(entry: u8, register: u8, used: u8) -> Raw {
    Raw {
        tag: INPUT_TAG,
        register,
        used,
        first_vgpr: FIRST_INPUT_VGPR + INPUT_VGPR_STEP * entry,
        last: (u8::BITS - 1 - used.leading_zeros()) as u8,
    }
}

/// The VGPRs `entries` hand back.
fn vgprs_of(entries: &[Raw]) -> u32 {
    entries
        .iter()
        .fold(0, |mask, e| mask | u32::from(e.used) << e.first_vgpr)
}

fn put(record: &mut [u8], at: usize, value: u32) {
    record[at..at + DWORD].copy_from_slice(&value.to_le_bytes());
}

/// A record holding `entries`, its count `count` and VGPR mask `mask`.
fn record_with(entries: &[Raw], count: u32, mask: u32) -> Vec<u8> {
    let mut record = vec![0; RECORD_END];
    for (slot, e) in entries.iter().enumerate() {
        let at = INPUT_RECORD_AT + slot * INPUT_ENTRY_BYTES;
        record[at..at + INPUT_ENTRY_BYTES].copy_from_slice(&[
            e.tag,
            e.register,
            e.used,
            e.first_vgpr,
            e.last,
        ]);
    }
    put(&mut record, INPUT_COUNT_AT, count);
    put(&mut record, INPUT_VGPRS_AT, mask);
    record
}

/// A record whose count and mask agree with `entries`.
fn record(entries: &[Raw]) -> Vec<u8> {
    record_with(entries, entries.len() as u32, vgprs_of(entries))
}

/// Position xyz, colour xyzw and a coordinate xy, in registers 0 to 2:
/// v4-v6, v8-v11 and v12-v13.
fn three() -> [Raw; 3] {
    [raw(0, 0, XYZ), raw(1, 1, XYZW), raw(2, 2, XY)]
}

fn refusal(entries: &[Raw]) -> InputRefusal {
    input_record(&record(entries), VGPRS).unwrap_err()
}

#[test]
fn three_inputs_land_at_v4_v8_and_v12() {
    let read = input_record(&record(&three()), VGPRS).unwrap().unwrap();
    let entry = |register, used, first_vgpr| InputEntry {
        register,
        used,
        first_vgpr,
    };
    assert_eq!(
        read,
        InputRecord {
            entries: vec![entry(0, XYZ, 4), entry(1, XYZW, 8), entry(2, XY, 12)],
            vertex_id: false,
            instance_id: false,
        }
    );
    assert_eq!(vgprs_of(&three()), 0x3f70);
}

#[test]
fn the_system_value_bits_name_the_vertex_and_instance_ids() {
    let inputs = three();
    for (bits, vertex_id, instance_id) in [
        (1 << VERTEX_ID_VGPR, true, false),
        (1 << INSTANCE_ID_VGPR, false, true),
        (SYSTEM_VALUE_VGPRS, true, true),
    ] {
        let mask = vgprs_of(&inputs) | bits;
        let read = input_record(&record_with(&inputs, 3, mask), VGPRS);
        let read = read.unwrap().unwrap();
        assert_eq!((read.vertex_id, read.instance_id), (vertex_id, instance_id));
    }
}

#[test]
fn no_entry_and_no_mask_is_no_fetch() {
    assert_eq!(input_record(&record(&[]), VGPRS), Ok(None));
    // The records of shaders with no fetch run on past the mask.
    assert_eq!(input_record(&vec![0; RECORD_END * 2], 0), Ok(None));
}

#[test]
fn a_record_that_ends_before_its_mask_is_short() {
    let mut cut = record(&three());
    cut.pop();
    let len = cut.len();
    assert_eq!(input_record(&cut, VGPRS), Err(InputRefusal::Short { len }));
}

#[test]
fn more_entries_than_fit_below_v32_are_refused() {
    assert_eq!(MAX_INPUTS, 7);
    let fit: Vec<Raw> = (0..MAX_INPUTS as u8).map(|i| raw(i, i, XYZW)).collect();
    assert!(input_record(&record(&fit), u16::MAX).is_ok());
    let over = record_with(&fit, MAX_INPUTS as u32 + 1, vgprs_of(&fit));
    assert_eq!(
        input_record(&over, u16::MAX),
        Err(InputRefusal::Count(MAX_INPUTS as u32 + 1))
    );
    let huge = record_with(&fit, u32::MAX, vgprs_of(&fit));
    assert_eq!(
        input_record(&huge, u16::MAX),
        Err(InputRefusal::Count(u32::MAX))
    );
}

#[test]
fn an_entry_with_another_tag_is_refused() {
    let mut inputs = three();
    inputs[1].tag = INPUT_TAG + 1;
    let tag = INPUT_TAG + 1;
    assert_eq!(refusal(&inputs), InputRefusal::Tag { entry: 1, tag });
}

#[test]
fn an_entry_using_no_component_or_a_fifth_is_refused() {
    for used in [0, ALL_COMPONENTS + 1] {
        let mut inputs = three();
        inputs[2].used = used;
        assert_eq!(refusal(&inputs), InputRefusal::Used { entry: 2, used });
    }
}

#[test]
fn an_entry_out_of_place_or_past_the_vgpr_count_is_refused() {
    let mut inputs = three();
    inputs[1].first_vgpr += 1;
    let first = inputs[1].first_vgpr;
    let vgprs = VGPRS;
    assert_eq!(
        refusal(&inputs),
        InputRefusal::Vgpr {
            entry: 1,
            first,
            vgprs
        }
    );
    // v13 is the last VGPR of the third entry: 13 VGPRs end below it.
    let vgprs = 13;
    assert!(input_record(&record(&three()), vgprs + 1).is_ok());
    assert_eq!(
        input_record(&record(&three()), vgprs),
        Err(InputRefusal::Vgpr {
            entry: 2,
            first: 12,
            vgprs
        })
    );
}

#[test]
fn a_last_component_that_is_not_the_highest_used_is_refused() {
    let mut inputs = three();
    inputs[0].last = 3;
    assert_eq!(refusal(&inputs), InputRefusal::Last { entry: 0, last: 3 });
}

#[test]
fn two_entries_of_one_register_are_refused() {
    let inputs = [raw(0, 5, XYZ), raw(1, 5, XY)];
    assert_eq!(
        refusal(&inputs),
        InputRefusal::Register {
            entry: 1,
            register: 5
        }
    );
}

#[test]
fn a_set_byte_past_the_count_is_refused() {
    let inputs = three();
    // Each byte of the first slot past the count, and of the last slot.
    for (slot, byte) in (0..INPUT_ENTRY_BYTES)
        .map(|byte| (3, byte))
        .chain([(INPUT_SLOTS - 1, INPUT_ENTRY_BYTES - 1)])
    {
        let mut bytes = record(&inputs);
        bytes[INPUT_RECORD_AT + slot * INPUT_ENTRY_BYTES + byte] = 1;
        assert_eq!(
            input_record(&bytes, VGPRS),
            Err(InputRefusal::Tail { slot })
        );
    }
    // With no count, every slot is past it.
    let stray = record_with(&inputs, 0, 0);
    assert_eq!(
        input_record(&stray, VGPRS),
        Err(InputRefusal::Tail { slot: 0 })
    );
}

#[test]
fn a_mask_that_is_not_the_entries_vgprs_and_system_values_is_refused() {
    let inputs = three();
    let entries = vgprs_of(&inputs);
    for found in [entries & !(1 << 4), entries | 1 << 7, entries | 1 << 1, 0] {
        let bytes = record_with(&inputs, 3, found);
        assert_eq!(
            input_record(&bytes, VGPRS),
            Err(InputRefusal::VgprMask { found, entries })
        );
    }
    // A mask with no entry: only system values, or an entry's VGPRs.
    for found in [1 << VERTEX_ID_VGPR, entries] {
        let bytes = record_with(&[], 0, found);
        assert_eq!(
            input_record(&bytes, VGPRS),
            Err(InputRefusal::VgprMask { found, entries: 0 })
        );
    }
}

/// Evidence whose stage record is `record`.
fn evidence(record: Vec<u8>) -> Evidence {
    Evidence {
        record,
        user_sgpr_table: Ok(Vec::new()),
        second_table: Ok(Vec::new()),
        same_in_all: Ok(None),
        psv0: Ok(None),
        isg1: Ok(None),
        osg1: Ok(None),
    }
}

/// A record's high half of its VGPR dword, which is not the count.
const VGPRS_HIGH_HALF: u32 = 0x220 << 16;

#[test]
fn evidence_reads_its_record_with_the_records_vgpr_count() {
    let mut bytes = record(&three());
    put(
        &mut bytes,
        VGPRS_AT as usize,
        VGPRS_HIGH_HALF | u32::from(VGPRS),
    );
    assert!(evidence(bytes.clone()).input_record().unwrap().is_some());
    let vgprs = 13;
    put(
        &mut bytes,
        VGPRS_AT as usize,
        VGPRS_HIGH_HALF | u32::from(vgprs),
    );
    let first = 12;
    assert_eq!(
        evidence(bytes).input_record(),
        Err(InputRefusal::Vgpr {
            entry: 2,
            first,
            vgprs
        })
    );
    let short = vec![0; VGPRS_AT as usize];
    assert_eq!(
        evidence(short).input_record(),
        Err(InputRefusal::Short {
            len: VGPRS_AT as usize
        })
    );
}

/// An input element with no system value, all its components used.
fn element(name: &str, register: u32, mask: u8) -> SignatureElement {
    SignatureElement {
        name: name.to_string(),
        index: 0,
        system_value: NOT_A_SYSTEM_VALUE,
        register,
        mask,
        used: mask,
    }
}

/// The elements of [`three`]'s signature.
fn three_elements() -> Vec<SignatureElement> {
    vec![
        element("POSITION", 0, XYZ),
        element("COLOR", 1, XYZW),
        element("TEXCOORD", 2, XY),
    ]
}

/// A signature part's data holding `elements`, in the standard layout:
/// the header, the elements, then their names.
fn isg1(elements: &[SignatureElement]) -> Vec<u8> {
    let header = 2 * DWORD;
    let mut names = Vec::new();
    let mut part = Vec::new();
    part.extend((elements.len() as u32).to_le_bytes());
    part.extend((header as u32).to_le_bytes());
    let names_at = header + elements.len() * SIGNATURE_ELEMENT_BYTES;
    for e in elements {
        let name_at = (names_at + names.len()) as u32;
        names.extend(e.name.bytes().chain([0]));
        let masks = u32::from_le_bytes([e.mask, e.used, 0, 0]);
        let stream = 0;
        let component_type = 3;
        let precision = 0;
        for field in [
            stream,
            name_at,
            e.index,
            e.system_value,
            component_type,
            e.register,
            masks,
            precision,
        ] {
            part.extend(field.to_le_bytes());
        }
    }
    part.extend(names);
    part
}

#[test]
fn a_signature_gives_its_elements() {
    let mut elements = three_elements();
    elements[1].index = 1;
    elements[2].used = 0x1;
    elements.push(SignatureElement {
        system_value: VERTEX_ID,
        ..element("SV_VertexID", 3, 0x1)
    });
    assert_eq!(signature(&isg1(&elements)), Ok(elements));
    assert_eq!(signature(&isg1(&[])), Ok(Vec::new()));
}

#[test]
fn a_signature_cut_short_is_refused() {
    let part = isg1(&three_elements());
    let names_at = 2 * DWORD + 3 * SIGNATURE_ELEMENT_BYTES;
    for len in [0, DWORD, 2 * DWORD + SIGNATURE_ELEMENT_BYTES, names_at - 1] {
        assert_eq!(
            signature(&part[..len]),
            Err(InputRefusal::Signature { len })
        );
    }
    // An element offset past the part.
    let mut moved = part.clone();
    put(&mut moved, SIGNATURE_ELEMENTS_AT, u32::MAX);
    let len = part.len();
    assert_eq!(signature(&moved), Err(InputRefusal::Signature { len }));
}

#[test]
fn a_name_outside_the_part_or_with_no_end_is_refused() {
    let part = isg1(&three_elements());
    let mut outside = part.clone();
    let second_name = 2 * DWORD + SIGNATURE_ELEMENT_BYTES + ELEMENT_NAME_AT;
    put(&mut outside, second_name, part.len() as u32);
    assert_eq!(
        signature(&outside),
        Err(InputRefusal::SignatureName { element: 1 })
    );
    // The last name loses its end.
    let mut endless = part;
    endless.pop();
    assert_eq!(
        signature(&endless),
        Err(InputRefusal::SignatureName { element: 2 })
    );
}

#[test]
fn a_signature_of_more_elements_than_slots_is_refused() {
    let fit: Vec<_> = (0..INPUT_SLOTS as u32)
        .map(|r| element("TEXCOORD", r, XY))
        .collect();
    assert!(signature(&isg1(&fit)).is_ok());
    let mut over = isg1(&fit);
    let count = INPUT_SLOTS as u32 + 1;
    put(&mut over, SIGNATURE_COUNT_AT, count);
    assert_eq!(signature(&over), Err(InputRefusal::SignatureCount(count)));
}

#[test]
fn the_record_agrees_with_the_signature_it_was_read_beside() {
    let read = input_record(&record(&three()), VGPRS).unwrap().unwrap();
    let elements = three_elements();
    assert!(!signature_differs(Some(&read), &elements));
    // An element declared and never read has no entry.
    let mut unused = elements.clone();
    unused.push(SignatureElement {
        used: 0,
        ..element("NORMAL", 3, XYZ)
    });
    assert!(!signature_differs(Some(&read), &unused));
    // A used mask, a register, an order or an element that differs.
    let mut used = elements.clone();
    used[0].used = XY;
    let mut register = elements.clone();
    register[2].register = 4;
    let mut order = elements.clone();
    order.swap(0, 1);
    let mut more = elements.clone();
    more.push(element("NORMAL", 3, XYZ));
    for differs in [used, register, order, more, elements[..2].to_vec()] {
        assert!(signature_differs(Some(&read), &differs), "{differs:?}");
    }
}

#[test]
fn the_records_system_values_agree_with_the_signatures() {
    let instance_id = SignatureElement {
        system_value: INSTANCE_ID,
        ..element("SV_InstanceID", 3, 0x1)
    };
    let mut elements = three_elements();
    elements.push(instance_id);
    let mask = vgprs_of(&three()) | 1 << INSTANCE_ID_VGPR;
    let read = input_record(&record_with(&three(), 3, mask), VGPRS);
    let read = read.unwrap().unwrap();
    assert!(!signature_differs(Some(&read), &elements));
    assert!(signature_differs(Some(&read), &three_elements()));
    let plain = input_record(&record(&three()), VGPRS).unwrap().unwrap();
    assert!(signature_differs(Some(&plain), &elements));
}

#[test]
fn a_shader_with_no_fetch_has_only_system_value_or_unused_inputs() {
    let vertex_id = SignatureElement {
        system_value: VERTEX_ID,
        ..element("SV_VertexID", 0, 0x1)
    };
    let unused = SignatureElement {
        used: 0,
        ..element("COLOR", 1, XYZW)
    };
    assert!(!signature_differs(None, &[vertex_id.clone(), unused]));
    assert!(!signature_differs(None, &[]));
    assert!(signature_differs(
        None,
        &[vertex_id, element("COLOR", 1, XYZW)]
    ));
}

#[test]
fn every_refusal_says_its_name() {
    let refusals = [
        InputRefusal::Short { len: 0 },
        InputRefusal::Count(8),
        InputRefusal::Tag { entry: 0, tag: 0 },
        InputRefusal::Used { entry: 0, used: 0 },
        InputRefusal::Vgpr {
            entry: 0,
            first: 0,
            vgprs: 0,
        },
        InputRefusal::Last { entry: 0, last: 0 },
        InputRefusal::Register {
            entry: 0,
            register: 0,
        },
        InputRefusal::Tail { slot: 0 },
        InputRefusal::VgprMask {
            found: 0,
            entries: 0,
        },
        InputRefusal::Signature { len: 0 },
        InputRefusal::SignatureName { element: 0 },
        InputRefusal::SignatureCount(0),
    ];
    for refusal in refusals {
        assert!(refusal.to_string().starts_with(refusal.name()), "{refusal}");
    }
}
