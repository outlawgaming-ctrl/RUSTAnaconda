//! Records and signatures built here from named fields: no game bytes
//! (DATA-RULES.md).

use super::*;
use crate::container::{Evidence, VGPRS_AT};
use anaconda_rdna::Wave;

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

#[test]
fn a_signature_part_not_read_is_refused_by_its_own_name() {
    let mut bytes = record(&three());
    put(&mut bytes, VGPRS_AT as usize, u32::from(VGPRS));
    let unread = ContainerError::Missing("ISG1 part");
    let shader = Evidence {
        isg1: Err(unread.clone()),
        ..evidence(bytes.clone())
    };
    assert_eq!(
        shader.vertex_inputs(),
        Err(InputRefusal::SignatureUnread(unread))
    );
    // No part at all is no elements, for the plan to refuse.
    let (_, elements) = evidence(bytes).vertex_inputs().unwrap().unwrap();
    assert!(elements.is_empty());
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
        InputRefusal::SignatureUnread(ContainerError::Missing("")),
        InputRefusal::Layout,
        InputRefusal::Unfed {
            register: 0,
            semantic: None,
        },
        InputRefusal::Unfed {
            register: 0,
            semantic: Some(String::new()),
        },
        InputRefusal::Twice {
            semantic: String::new(),
        },
        InputRefusal::Format(0),
        InputRefusal::Component {
            semantic: String::new(),
            used: 0,
            format: 0,
        },
        InputRefusal::Class {
            semantic: String::new(),
            class: 0,
            step: 0,
        },
        InputRefusal::AppendAligned {
            semantic: String::new(),
        },
        InputRefusal::Unaligned {
            semantic: String::new(),
            offset: 0,
        },
        InputRefusal::NoCall,
    ];
    for refusal in refusals {
        assert!(refusal.to_string().starts_with(refusal.name()), "{refusal}");
    }
}

/// The class of a per-instance element
/// (`D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA`).
const PER_INSTANCE: u32 = 1;
/// The slot the title puts its per-instance descs on.
const INSTANCE_SLOT: u32 = 31;
/// A format the fetch does not read (`DXGI_FORMAT_R16G16B16A16_UNORM`).
const UNREAD_FORMAT: u32 = 11;

/// A per-vertex layout element on slot 0.
fn layout_element(semantic: &str, format: u32, offset: u32) -> InputElement {
    InputElement {
        semantic: semantic.to_string(),
        index: 0,
        format,
        slot: 0,
        offset,
        class: PER_VERTEX,
        step: 0,
    }
}

/// A layout feeding [`three`]: position, colour bytes and a coordinate at
/// 0, 12 and 16.
fn three_layout() -> Vec<InputElement> {
    vec![
        layout_element("POSITION", R32G32B32_FLOAT, 0),
        layout_element("COLOR", R8G8B8A8_UNORM, 12),
        layout_element("TEXCOORD", R32G32_FLOAT, 16),
    ]
}

/// The plan of [`three`] with [`three_elements`] and `layout`.
fn plan_of(layout: &[InputElement]) -> Result<Fetch, InputRefusal> {
    let record = input_record(&record(&three()), VGPRS).unwrap().unwrap();
    plan(&record, &three_elements(), Some(layout))
}

/// [`three_layout`] with its element `n` changed by `change`.
fn changed(n: usize, change: impl FnOnce(&mut InputElement)) -> Vec<InputElement> {
    let mut layout = three_layout();
    change(&mut layout[n]);
    layout
}

#[test]
fn each_format_is_planned_and_the_reads_are_the_largest_end() {
    let input = |semantic: &str, first_vgpr, used, format, offset| Input {
        semantic: semantic.to_string(),
        first_vgpr,
        used,
        format,
        slot: 0,
        offset,
    };
    assert_eq!(
        plan_of(&three_layout()),
        Ok(Fetch {
            inputs: vec![
                input("POSITION0", 4, XYZ, R32G32B32_FLOAT, 0),
                input("COLOR0", 8, XYZW, R8G8B8A8_UNORM, 12),
                input("TEXCOORD0", 12, XY, R32G32_FLOAT, 16),
            ],
            slots: vec![FetchedSlot { slot: 0, reads: 24 }],
        })
    );
}

#[test]
fn names_are_joined_without_case_and_unused_elements_ignored() {
    let mut layout = three_layout();
    layout[0].semantic = "position".to_string();
    layout[2].semantic = "TexCoord".to_string();
    // No entry names it: its format, class, offset and slot are not looked at.
    layout.push(InputElement {
        semantic: "NORMAL".to_string(),
        index: 0,
        format: UNREAD_FORMAT,
        slot: INSTANCE_SLOT,
        offset: APPEND_ALIGNED,
        class: PER_INSTANCE,
        step: 1,
    });
    // Nor is another index of a used name.
    layout.push(InputElement {
        index: 1,
        ..layout[1].clone()
    });
    assert_eq!(plan_of(&layout), plan_of(&three_layout()));
    assert!(plan_of(&layout).is_ok());
}

#[test]
fn a_layout_not_read_is_refused() {
    let record = input_record(&record(&three()), VGPRS).unwrap().unwrap();
    assert_eq!(
        plan(&record, &three_elements(), None),
        Err(InputRefusal::Layout)
    );
}

#[test]
fn an_entry_with_no_element_is_unfed() {
    let mut layout = three_layout();
    layout.remove(1);
    assert_eq!(
        plan_of(&layout),
        Err(InputRefusal::Unfed {
            register: 1,
            semantic: Some("COLOR0".to_string()),
        })
    );
    // Another index of the name does not feed it.
    let other = changed(1, |e| e.index = 1);
    assert_eq!(plan_of(&other), plan_of(&layout));
    let record = input_record(&record(&three()), VGPRS).unwrap().unwrap();
    assert_eq!(
        plan(&record, &[], Some(&three_layout())),
        Err(InputRefusal::Unfed {
            register: 0,
            semantic: None,
        })
    );
}

#[test]
fn two_elements_of_one_semantic_are_refused() {
    let mut layout = three_layout();
    layout.push(layout_element("color", R8G8B8A8_UNORM, 20));
    assert_eq!(
        plan_of(&layout),
        Err(InputRefusal::Twice {
            semantic: "COLOR0".to_string()
        })
    );
}

#[test]
fn a_format_the_fetch_does_not_read_is_refused() {
    let layout = changed(2, |e| e.format = UNREAD_FORMAT);
    assert_eq!(plan_of(&layout), Err(InputRefusal::Format(UNREAD_FORMAT)));
}

#[test]
fn unsigned_bytes_are_read_as_their_own_format() {
    let layout = changed(1, |e| e.format = R8G8B8A8_UINT);
    let planned = plan_of(&layout).unwrap();
    assert_eq!(planned.inputs[1].format, R8G8B8A8_UINT);
    assert_eq!(fetch_format(R8G8B8A8_UINT), Some(Format::Uint8x4));
}

/// The formats of step 96: one and four floats, and four half floats, whose
/// eight bytes count in what a vertex is read for.
#[test]
fn one_and_four_floats_and_four_half_floats_are_read() {
    for (format, read, bytes) in [
        (R32_FLOAT, Format::Float32 { components: 1 }, 4),
        (R32G32B32A32_FLOAT, Format::Float32 { components: 4 }, 16),
        (R16G16B16A16_FLOAT, Format::Float16x4, 8),
    ] {
        assert_eq!(fetch_format(format), Some(read), "{format}");
        let components = u32::from(read.components());
        assert_eq!(format_shape(format), Some((components, bytes)), "{format}");
    }
    let layout = changed(2, |e| e.format = R16G16B16A16_FLOAT);
    let planned = plan_of(&layout).unwrap();
    assert_eq!(planned.slots[0].reads, 24, "eight bytes from 16");
    let run = planned.executable(&three_record());
    assert_eq!(run.inputs[2].format, Format::Float16x4);
}

#[test]
fn a_used_component_the_format_lacks_is_refused() {
    let layout = changed(1, |e| e.format = R32G32B32_FLOAT);
    assert_eq!(
        plan_of(&layout),
        Err(InputRefusal::Component {
            semantic: "COLOR0".to_string(),
            used: XYZW,
            format: R32G32B32_FLOAT,
        })
    );
}

#[test]
fn an_element_not_read_once_a_vertex_is_refused() {
    let class = |class, step| {
        Err(InputRefusal::Class {
            semantic: "TEXCOORD0".to_string(),
            class,
            step,
        })
    };
    let layout = changed(2, |e| e.class = PER_INSTANCE);
    assert_eq!(plan_of(&layout), class(PER_INSTANCE, 0));
    let layout = changed(2, |e| e.step = 1);
    assert_eq!(plan_of(&layout), class(PER_VERTEX, 1));
}

#[test]
fn an_entry_fed_only_by_a_per_instance_desc_is_class() {
    // The title's slot-31 per-instance desc, in a format the fetch does not
    // read: Class, not Unfed or Format.
    let layout = changed(1, |e| {
        e.slot = INSTANCE_SLOT;
        e.class = PER_INSTANCE;
        e.step = 1;
        e.format = UNREAD_FORMAT;
    });
    assert_eq!(
        plan_of(&layout),
        Err(InputRefusal::Class {
            semantic: "COLOR0".to_string(),
            class: PER_INSTANCE,
            step: 1,
        })
    );
}

#[test]
fn an_append_aligned_offset_is_its_own_refusal_not_unaligned() {
    let layout = changed(2, |e| e.offset = APPEND_ALIGNED);
    assert_eq!(
        plan_of(&layout),
        Err(InputRefusal::AppendAligned {
            semantic: "TEXCOORD0".to_string()
        })
    );
}

#[test]
fn an_offset_the_fetch_cannot_read_is_unaligned() {
    let unaligned = |offset| {
        Err(InputRefusal::Unaligned {
            semantic: "TEXCOORD0".to_string(),
            offset,
        })
    };
    let layout = changed(2, |e| e.offset = 18);
    assert_eq!(plan_of(&layout), unaligned(18));
    // Aligned, but its bytes end past the largest offset.
    let last = APPEND_ALIGNED - (OFFSET_ALIGNMENT - 1);
    let layout = changed(2, |e| e.offset = last);
    assert_eq!(plan_of(&layout), unaligned(last));
}

/// What this proves (§12.4 step 141): each slot is listed once, as the inputs
/// first name them, with what its own inputs read, and an input runs on the
/// buffer of its slot.
#[test]
fn elements_on_several_slots_are_read_each_from_its_own_buffer() {
    // The position on slot 5 after the coordinate, the colour on slot 2.
    let mut layout = changed(1, |e| {
        e.slot = 2;
        e.offset = 32;
    });
    (layout[0].slot, layout[0].offset) = (5, 8);
    (layout[2].slot, layout[2].offset) = (5, 0);
    let planned = plan_of(&layout).unwrap();
    let fetched = |slot, reads| FetchedSlot { slot, reads };
    assert_eq!(planned.slots, [fetched(5, 20), fetched(2, 36)]);
    let run = planned.executable(&three_record());
    let buffers: Vec<_> = run.inputs.iter().map(|i| (i.buffer, i.offset)).collect();
    assert_eq!(buffers, [(0, 8), (1, 32), (0, 0)]);
    // One slot that is not 0 is one buffer.
    let mut layout = three_layout();
    layout.iter_mut().for_each(|e| e.slot = 1);
    let planned = plan_of(&layout).unwrap();
    assert_eq!(planned.slots, [fetched(1, 24)]);
    assert_eq!(planned.executable(&three_record()).buffers(), 1);
}

/// `s_swappc_b64 s[4:5], s[4:5]`: the call at dword 0 the scan is behind.
const CALL: u32 = 0xbe84_2104;
/// `s_mov_b32 s8, s4`: a read of the link pair's low dword.
const READ_S4: u32 = 0xbe88_0304;
/// `s_mov_b32 s5, 0`.
const ZERO_S5: u32 = 0xbe85_0380;
/// `s_mov_b32 s8, s5`.
const READ_S5: u32 = 0xbe88_0305;
/// `s_setpc_b64 s[8:9]`.
const JUMP_S8: u32 = 0xbe80_2008;
/// `s_movrels_b32 s8, s9`: a read of the SGPR s9 plus M0 names.
const INDEXED_READ: u32 = 0xbe88_2e09;
/// `s_cselect_b32 s8, s9, s10`: it reads SCC.
const SELECT: u32 = 0x8508_0a09;
/// `s_cmp_eq_u32 s8, s9`: it writes SCC.
const COMPARE: u32 = 0xbf06_0908;
/// `s_cbranch_scc1 1`.
const SKIP_ONE: u32 = 0xbf85_0001;
/// `s_cbranch_scc1 2`.
const SKIP_TWO: u32 = 0xbf85_0002;
/// `s_branch 1`.
const JUMP_ONE: u32 = 0xbf82_0001;
/// `v_mov_b32_e32 v1, 0`.
const ZERO_V1: u32 = 0x7e02_0280;
/// `v_mov_b32_e32 v20, v<n>` for VGPR `n`.
const fn copy_to_v20(n: u32) -> u32 {
    0x7e28_0300 | n
}
/// `v_frexp_mant_f16_e32 v0, v1`, which the interpreter refuses.
const REFUSED: u32 = 0x7e00_b301;
/// `s_mov_b64 s[8:9], exec`.
const READ_EXEC: u32 = 0xbe88_047e;
/// `s_nop 0`.
const NOP: u32 = 0xbf80_0000;
/// `v_fmac_f32_e32 v7, v4, v5`: it adds v7 to the product.
const FMAC_V7: u32 = 0x560e_0b04;
/// `v_swap_b32 v4, v7` and `v_swap_b32 v7, v4`: each reads both.
const SWAPS: [u32; 2] = [0x7e08_cb07, 0x7e0e_cb04];
/// `v_mov_b32_dpp v20, v4 row_shr:1 row_mask:0xf bank_mask:0xf`: lane 0
/// of each row keeps v20.
const DPP_SHIFT: [u32; 2] = [0x7e28_02fa, 0xff01_1104];
/// The same with `bound_ctrl:1`: lane 0 of each row reads 0.
const DPP_SHIFT_BOUND: [u32; 2] = [0x7e28_02fa, 0xff09_1104];
/// `v_permlane16_b32 v20, v4, s8, s9`.
const PERMUTE: [u32; 2] = [0xd777_0014, 0x0024_1104];
/// The same with `op_sel:[1,0]` (`fi`).
const PERMUTE_FI: [u32; 2] = [0xd777_0814, 0x0024_1104];
/// `v_writelane_b32 v1, s8, 0`.
const WRITE_LANE_V1: [u32; 2] = [0xd761_0001, 0x0001_0008];
/// `s_cbranch_vccz 1`.
const VCCZ_SKIP: u32 = 0xbf86_0001;
/// `v_interp_p1_f32_e32 v20, v4, attr0.x`: it reads M0.
const INTERP: u32 = 0xc850_0004;
/// `v_interp_p1ll_f16 v20, v4, attr0.x`: it reads M0.
const INTERP_HALF: [u32; 2] = [0xd742_0014, 0x0002_0800];
/// `s_mov_b32 s8, s0`.
const READ_S0: u32 = 0xbe88_0300;
/// `s_mov_b32 s8, s6`.
const READ_S6: u32 = 0xbe88_0306;
/// `s_mov_b32 s8, s1`.
const READ_S1: u32 = 0xbe88_0301;
/// `s_mov_b32 s1, 0`.
const ZERO_S1: u32 = 0xbe81_0380;
/// `s_cmov_b32 s1, s9`.
const COPY_IF_S1: u32 = 0xbe81_0509;
/// `s_mov_b64 s[0:1], 0` as the decoder shows it, with SDST 1: a
/// misaligned tuple.
const ZERO_S0_PAIR_MISALIGNED: u32 = 0xbe81_0480;
/// `s_mov_b32 exec_lo, 0`.
const ZERO_EXEC_LO: u32 = 0xbefe_0380;
/// `buffer_load_dword v1, v4, s[8:11], 0 offen`: v1 is written.
const LOAD_V1: [u32; 2] = [0xe030_1000, 0x8002_0104];
/// `buffer_store_dword v7, v4, s[8:11], 0 offen`.
const STORE_V7: [u32; 2] = [0xe070_1000, 0x8002_0704];
/// `s_cbranch_scc1 65532`, from dword 4 back to dword 1.
const BACK_TO_1: u32 = 0xbf85_fffc;
/// `v_frexp_mant_f16_e32 v0, s4`, which the interpreter refuses.
const REFUSED_S4: u32 = 0x7e00_b204;
/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;

#[test]
fn each_scanned_word_is_the_instruction_meant() {
    use anaconda_rdna::{decode_wave, Wave};
    for (word, text) in [
        (CALL, "s_swappc_b64 s[4:5], s[4:5]"),
        (READ_S4, "s_mov_b32 s8, s4"),
        (ZERO_S5, "s_mov_b32 s5, 0"),
        (READ_S5, "s_mov_b32 s8, s5"),
        (JUMP_S8, "s_setpc_b64 s[8:9]"),
        (INDEXED_READ, "s_movrels_b32 s8, s9"),
        (SELECT, "s_cselect_b32 s8, s9, s10"),
        (COMPARE, "s_cmp_eq_u32 s8, s9"),
        (SKIP_ONE, "s_cbranch_scc1 1"),
        (SKIP_TWO, "s_cbranch_scc1 2"),
        (JUMP_ONE, "s_branch 1"),
        (ZERO_V1, "v_mov_b32_e32 v1, 0"),
        (copy_to_v20(7), "v_mov_b32_e32 v20, v7"),
        (REFUSED, "v_frexp_mant_f16_e32 v0, v1"),
        (READ_EXEC, "s_mov_b64 s[8:9], exec"),
        (FMAC_V7, "v_fmac_f32_e32 v7, v4, v5"),
        (SWAPS[0], "v_swap_b32 v4, v7"),
        (SWAPS[1], "v_swap_b32 v7, v4"),
        (VCCZ_SKIP, "s_cbranch_vccz 1"),
        (INTERP, "v_interp_p1_f32_e32 v20, v4, attr0.x"),
        (READ_S0, "s_mov_b32 s8, s0"),
        (READ_S6, "s_mov_b32 s8, s6"),
        (READ_S1, "s_mov_b32 s8, s1"),
        (ZERO_S1, "s_mov_b32 s1, 0"),
        (COPY_IF_S1, "s_cmov_b32 s1, s9"),
        (ZERO_S0_PAIR_MISALIGNED, "s_mov_b64 s[0:1], 0"),
        (ZERO_EXEC_LO, "s_mov_b32 exec_lo, 0"),
        (BACK_TO_1, "s_cbranch_scc1 65532"),
        (REFUSED_S4, "v_frexp_mant_f16_e32 v0, s4"),
    ] {
        let (inst, dwords) = decode_wave(&[word], 0, Wave::Wave64).unwrap();
        assert_eq!((inst.to_string().as_str(), dwords), (text, 1));
    }
    for (words, text) in [
        (
            DPP_SHIFT,
            "v_mov_b32_dpp v20, v4 row_shr:1 row_mask:0xf bank_mask:0xf",
        ),
        (
            DPP_SHIFT_BOUND,
            "v_mov_b32_dpp v20, v4 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        ),
        (PERMUTE, "v_permlane16_b32 v20, v4, s8, s9"),
        (PERMUTE_FI, "v_permlane16_b32 v20, v4, s8, s9 op_sel:[1,0]"),
        (WRITE_LANE_V1, "v_writelane_b32 v1, s8, 0"),
        (LOAD_V1, "buffer_load_dword v1, v4, s[8:11], 0 offen"),
        (STORE_V7, "buffer_store_dword v7, v4, s[8:11], 0 offen"),
        (INTERP_HALF, "v_interp_p1ll_f16 v20, v4, attr0.x"),
    ] {
        let (inst, dwords) = decode_wave(&words, 0, Wave::Wave64).unwrap();
        assert_eq!((inst.to_string().as_str(), dwords), (text, 2));
    }
}

/// The record of [`three`]: v4-v6, v8-v11 and v12-v13; v7 is a gap.
fn three_record() -> InputRecord {
    input_record(&record(&three()), VGPRS).unwrap().unwrap()
}

/// The scan behind the call of `program`, whose fetch hands back `record`.
fn scanned(program: &[u32], record: &InputRecord) -> Option<BehindCall> {
    let cases = crate::emit::reach(&mut crate::emit::Emitter::surveying(program, Wave::Wave64));
    behind_call(&cases, record)
}

/// The scan's result for `program`, with [`three_record`].
fn scan(program: &[u32]) -> Result<(), InputRefusal> {
    scanned(program, &three_record()).unwrap().result()
}

fn fetch_reads(registers: &[&str]) -> Result<(), InputRefusal> {
    Err(InputRefusal::FetchReads {
        registers: registers.iter().map(|r| r.to_string()).collect(),
    })
}

#[test]
fn a_read_of_the_link_pair_or_a_register_jump_is_link_read() {
    let link_read = |at, mnemonic| Err(InputRefusal::LinkRead { at, mnemonic });
    assert_eq!(scan(&[CALL, READ_S4, ENDPGM]), link_read(1, "s_mov_b32"));
    // A read after every path wrote it reads the shader's own value.
    assert_eq!(scan(&[CALL, ZERO_S5, READ_S5, ENDPGM]), Ok(()));
    // Written on one path only: the other still reads the link.
    let one_path = [CALL, COMPARE, SKIP_ONE, ZERO_S5, READ_S5, ENDPGM];
    assert_eq!(scan(&one_path), link_read(4, "s_mov_b32"));
    assert_eq!(scan(&[CALL, JUMP_S8, ENDPGM]), link_read(1, "s_setpc_b64"));
    // A write alone reads nothing.
    assert_eq!(scan(&[CALL, ZERO_S5, ENDPGM]), Ok(()));
}

#[test]
fn a_move_through_an_index_in_m0_is_link_unchecked() {
    assert_eq!(
        scan(&[CALL, INDEXED_READ, ENDPGM]),
        Err(InputRefusal::LinkUnchecked {
            at: 1,
            mnemonic: "s_movrels_b32",
        })
    );
}

#[test]
fn scc_read_before_a_compare_writes_it_is_fetch_reads() {
    assert_eq!(scan(&[CALL, SELECT, ENDPGM]), fetch_reads(&["scc"]));
    assert_eq!(scan(&[CALL, COMPARE, SELECT, ENDPGM]), Ok(()));
}

#[test]
fn a_vgpr_the_fetch_does_not_hand_back_is_fetch_reads() {
    assert_eq!(scan(&[CALL, copy_to_v20(7), ENDPGM]), fetch_reads(&["v7"]));
    assert_eq!(scan(&[CALL, copy_to_v20(1), ENDPGM]), fetch_reads(&["v1"]));
    // An input's VGPR, and v0, the vertex index of every vertex wave.
    let handed_back = [CALL, copy_to_v20(4), copy_to_v20(0), ENDPGM];
    assert_eq!(scan(&handed_back), Ok(()));
    // v3 only with SV_InstanceID.
    let program = [CALL, copy_to_v20(3), ENDPGM];
    assert_eq!(scan(&program), fetch_reads(&["v3"]));
    let instanced = InputRecord {
        instance_id: true,
        ..three_record()
    };
    assert_eq!(scanned(&program, &instanced).unwrap().result(), Ok(()));
}

#[test]
fn a_write_on_one_branch_only_leaves_the_read_after_the_join_fetch_reads() {
    let one_branch = [CALL, COMPARE, SKIP_ONE, ZERO_V1, copy_to_v20(1), ENDPGM];
    assert_eq!(scan(&one_branch), fetch_reads(&["v1"]));
    // The path with the write reaches the join first; the other still
    // takes v1 out of what is written there.
    let written_first = [
        CALL,
        COMPARE,
        SKIP_TWO,
        ZERO_V1,
        JUMP_ONE,
        NOP,
        copy_to_v20(1),
        ENDPGM,
    ];
    assert_eq!(scan(&written_first), fetch_reads(&["v1"]));
    let both = [
        CALL,
        COMPARE,
        ZERO_V1,
        SKIP_ONE,
        NOP,
        copy_to_v20(1),
        ENDPGM,
    ];
    assert_eq!(scan(&both), Ok(()));
}

#[test]
fn what_stops_every_wave_reads_nothing_and_ends_the_path() {
    // The refused opcode reads v1; the read of v7 after it is not reached.
    let program = [CALL, REFUSED, copy_to_v20(7), ENDPGM];
    assert_eq!(scan(&program), Ok(()));
}

#[test]
fn an_exec_read_before_a_write_is_counted_only() {
    let found = scanned(&[CALL, READ_EXEC, ENDPGM], &three_record()).unwrap();
    assert_eq!((found.result(), found.exec_reads), (Ok(()), 1));
    assert_eq!(found.to_string(), "passes; exec read x1");
}

#[test]
fn a_program_with_no_call_at_dword_0_has_no_scan() {
    assert_eq!(scanned(&[NOP, ENDPGM], &three_record()), None);
}

/// The scan's result for the program of `parts`, with [`three_record`].
fn scan_parts(parts: &[&[u32]]) -> Result<(), InputRefusal> {
    scan(&parts.concat())
}

#[test]
fn v_fmac_and_an_exchange_read_their_destination() {
    for reads_v7 in [FMAC_V7, SWAPS[0], SWAPS[1]] {
        assert_eq!(scan(&[CALL, reads_v7, ENDPGM]), fetch_reads(&["v7"]));
    }
}

#[test]
fn a_lane_move_that_can_skip_lanes_is_not_a_whole_write() {
    let read_v20 = [copy_to_v20(20), ENDPGM];
    let shifted = scan_parts(&[&[CALL], &DPP_SHIFT, &read_v20]);
    assert_eq!(shifted, fetch_reads(&["v20"]));
    assert_eq!(scan_parts(&[&[CALL], &DPP_SHIFT_BOUND, &read_v20]), Ok(()));
    let permuted = scan_parts(&[&[CALL], &PERMUTE, &read_v20]);
    assert_eq!(permuted, fetch_reads(&["v20"]));
    assert_eq!(scan_parts(&[&[CALL], &PERMUTE_FI, &read_v20]), Ok(()));
}

#[test]
fn a_write_of_some_lanes_is_not_a_whole_write() {
    let read_v1 = [copy_to_v20(1), ENDPGM];
    let one_lane = scan_parts(&[&[CALL], &WRITE_LANE_V1, &read_v1]);
    assert_eq!(one_lane, fetch_reads(&["v1"]));
    let exec_changed = [CALL, ZERO_EXEC_LO, ZERO_V1, copy_to_v20(1), ENDPGM];
    assert_eq!(scan(&exec_changed), fetch_reads(&["v1"]));
}

#[test]
fn vcc_and_the_fetchs_sgprs_are_fetch_reads() {
    let vcc = scan(&[CALL, VCCZ_SKIP, NOP, ENDPGM]);
    assert_eq!(vcc, fetch_reads(&["vcc_lo", "vcc_hi"]));
    assert_eq!(scan(&[CALL, READ_S0, ENDPGM]), fetch_reads(&["s0"]));
    assert_eq!(scan(&[CALL, READ_S6, ENDPGM]), fetch_reads(&["s6"]));
    assert_eq!(scan(&[CALL, ZERO_S1, READ_S1, ENDPGM]), Ok(()));
}

#[test]
fn a_conditional_copy_writes_nothing_for_certain() {
    let copied = scan(&[CALL, COMPARE, COPY_IF_S1, READ_S1, ENDPGM]);
    assert_eq!(copied, fetch_reads(&["s1"]));
}

/// The instruction `words` start with, with its name without `_e32`/`_e64`.
fn decoded(words: &[u32]) -> (Instruction, &'static str) {
    let (inst, _) = anaconda_rdna::decode_wave(words, 0, anaconda_rdna::Wave::Wave64).unwrap();
    let name = base_name(inst.info.name);
    (inst, name)
}

// Lowering refuses these, so no scan reaches a case after them: their
// rules are checked on the instruction alone.

#[test]
fn a_buffer_load_writes_its_data_and_does_not_read_it() {
    let (inst, name) = decoded(&LOAD_V1);
    assert!(!reads_of(&inst, name).contains(&Reg::Vgpr(1)));
    let after = Written::default().after(&inst, name);
    assert!(after.regs.contains(&Reg::Vgpr(1)));
}

#[test]
fn a_buffer_store_reads_its_data_and_its_address_and_writes_neither() {
    let (inst, name) = decoded(&STORE_V7);
    for register in [7, 4] {
        assert!(reads_of(&inst, name).contains(&Reg::Vgpr(register)));
    }
    assert!(Written::default().after(&inst, name).regs.is_empty());
}

#[test]
fn a_misaligned_tuple_writes_nothing_for_certain() {
    let (inst, name) = decoded(&[ZERO_S0_PAIR_MISALIGNED]);
    let after = Written::default().after(&inst, name);
    assert!(!after.regs.iter().any(|reg| matches!(reg, Reg::Sgpr(_))));
}

#[test]
fn interpolation_and_an_allocation_request_read_m0() {
    /// `s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)`: it reads M0.
    const ALLOC_REQ: u32 = 0xbf90_0009;
    for words in [&[INTERP][..], &INTERP_HALF, &[ALLOC_REQ]] {
        let (inst, name) = decoded(words);
        assert!(reads_of(&inst, name).contains(&Reg::M0), "{name}");
    }
}

#[test]
fn a_loop_bodys_later_write_does_not_count_at_its_head() {
    let program = [CALL, copy_to_v20(1), ZERO_V1, COMPARE, BACK_TO_1, ENDPGM];
    assert_eq!(scan(&program), fetch_reads(&["v1"]));
    let written_before = [CALL, ZERO_V1, copy_to_v20(1), COMPARE, BACK_TO_1, ENDPGM];
    assert_eq!(scan(&written_before), Ok(()));
}

#[test]
fn what_stops_every_wave_is_still_looked_at_for_link_read() {
    assert_eq!(
        scan(&[CALL, REFUSED_S4, ENDPGM]),
        Err(InputRefusal::LinkRead {
            at: 1,
            mnemonic: "v_frexp_mant_f16_e32",
        })
    );
}

mod lowering;
