//! Shader containers built field by field, in the shape the title's have:
//! no game bytes (DATA-RULES.md). For the tests of the container, and of
//! other crates whose tests need one that is read.

use super::*;
use anaconda_pipeline::dxbc::{PART_COUNT_AT, PART_HEADER};

/// Where the test shaders keep their stage record, clear of the slots.
pub(super) const RECORD_AT: u64 = 0xb0;
/// A record long enough for a compute program's launch word.
pub(super) const COMPUTE_RECORD_BYTES: usize = LAUNCH_WORD_AT as usize + DWORD;
/// Where the test record's table rows go: after the code.
pub(super) const ROW: [u32; TABLE_ROW_DWORDS] = [1, 0, 2, 0, 8];
pub(super) const SECOND_ROW: [u32; TABLE_ROW_DWORDS] = [0x100, 0, 0, 1, 0x804];
/// The runtime info's size in the third revision of the public layout.
pub(super) const PSV0_INFO_SIZE: u32 = 52;
/// The stage slot the compute test containers use: not checked.
pub(super) const COMPUTE_TEST_SLOT: usize = 0;

/// An identity instruction carrying `bits`: a VOP3 `v_nop` with VGPR
/// sources and a literal third.
pub(super) fn identity_group(bits: u32) -> [u32; IDENTITY_GROUP] {
    let first = vop3::OPCODE.put(vop3::PREFIX.put(bits & 0xffff), VOP3_NOP);
    let [a, b, c] = vop3_sources::SRC;
    let second = c.put(b.put(a.put(0, 0x1a6), 0x194), LITERAL.into());
    [first, second, bits]
}

pub(super) fn identity() -> [u32; IDENTITY_DWORDS] {
    let (a, b) = (identity_group(0x1234_5678), identity_group(0x9abc_def0));
    [a[0], a[1], a[2], b[0], b[1], b[2]]
}

pub(super) fn bytes(dwords: &[u32]) -> Vec<u8> {
    dwords.iter().flat_map(|d| d.to_le_bytes()).collect()
}

/// [`fssm`] with the stage record `record`, whose head is filled in, and
/// `tail` after the code.
pub(super) fn fssm_with(slots: &[usize], record: &[u8], code: &[u8], tail: &[u8]) -> Vec<u8> {
    let mut payload = vec![0; RECORD_AT as usize];
    payload.extend_from_slice(record);
    for slot in 0..STAGE_SLOTS {
        let value = if slots.contains(&slot) {
            RECORD_AT
        } else {
            NO_STAGE
        };
        let at = STAGE_SLOTS_AT as usize + slot * 8;
        payload[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    let record = RECORD_AT as usize;
    let code_at = payload.len() as u64;
    payload[record..record + 8].copy_from_slice(&code_at.to_le_bytes());
    payload[record + 8..record + 16].copy_from_slice(&(code.len() as u64).to_le_bytes());
    payload.extend_from_slice(code);
    payload.extend_from_slice(tail);

    let mut shader = bytes(&[FSSM_TAG, FSSM_VERSION]);
    shader.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    shader.extend(payload);
    shader
}

/// A packed shader block that declares `unpacked` bytes for `shader`.
pub(super) fn xbch(shader: &[u8], unpacked: u64) -> Vec<u8> {
    let stream = miniz_oxide::deflate::compress_to_vec_zlib(shader, 6);
    let mut block = bytes(&[XBCH_TAG, XBCH_VERSION]);
    block.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    block.extend_from_slice(&unpacked.to_le_bytes());
    block.extend(stream);
    block
}

/// A `DXIL` part's data: the program header, then a table of `blocks`
/// (type, bytes) and the blocks.
pub(super) fn dxil(blocks: &[(u32, &[u8])]) -> Vec<u8> {
    let mut part = bytes(&[0x66, 0, DXIL_TAG, 0x106, 0, 0]);
    let rows = blocks.len() as u32;
    part.extend(bytes(&[XDAT_TAG, rows, rows * XDAT_ROW as u32]));
    let mut at = part.len() as u32 + rows * XDAT_ROW as u32;
    for (kind, block) in blocks {
        part.extend(bytes(&[*kind, at, block.len() as u32]));
        at += block.len() as u32;
    }
    for (_, block) in blocks {
        part.extend_from_slice(block);
    }
    part
}

/// A DXBC container of `parts` (tag, data).
pub(super) fn dxbc(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header = PART_COUNT_AT + 4 + parts.len() * 4;
    let size: usize = parts.iter().map(|(_, data)| PART_HEADER + data.len()).sum();
    let mut container = b"DXBC".to_vec();
    container.extend([0; 16]);
    container.extend(bytes(&[1, (header + size) as u32, parts.len() as u32]));
    let mut at = header;
    for (_, data) in parts {
        container.extend((at as u32).to_le_bytes());
        at += PART_HEADER + data.len();
    }
    for (tag, data) in parts {
        container.extend_from_slice(*tag);
        container.extend((data.len() as u32).to_le_bytes());
        container.extend_from_slice(data);
    }
    container
}

/// [`container_of`] with the `PSV0` part's data `psv0`.
pub(super) fn container_with_psv0(shader: &[u8], psv0: &[u8]) -> Vec<u8> {
    container_with(shader, psv0, &[3; 8])
}

/// The container of a vertex `program` whose record holds the VGPR count and
/// the inputs that `record` does, whose user-SGPR table holds `rows`, and
/// whose `ISG1` part's data is `isg1`.
#[cfg(test)]
pub(crate) fn fetching_vertex(
    program: &[u32],
    record: &[u8],
    rows: &[[u32; TABLE_ROW_DWORDS]],
    isg1: &[u8],
) -> Vec<u8> {
    let code = code(program);
    let (mut filled, tail) = record_with_rows(record.len(), &code, rows);
    let vgprs = VGPRS_AT as usize..VGPRS_AT as usize + DWORD;
    for held in [vgprs, input::INPUT_RECORD_AT..record.len()] {
        filled[held.clone()].copy_from_slice(&record[held]);
    }
    let shader = fssm_with(&[COMPUTE_TEST_SLOT], &filled, &code, &tail);
    container_with(&shader, &[1; 20], isg1)
}

/// The container of `shader`, its `PSV0` and `ISG1` parts' data as given.
fn container_with(shader: &[u8], psv0: &[u8], isg1: &[u8]) -> Vec<u8> {
    let block = xbch(shader, shader.len() as u64);
    let part = dxil(&[
        (XDAT_SAME_IN_ALL, &[7; 16]),
        (XDAT_PACKED_SHADER, &block),
        (7, &[9; 28]),
    ]);
    dxbc(&[
        (&PSV0_TAG.to_le_bytes(), psv0),
        (b"ISG1", isg1),
        (b"OSG1", &[4; 6]),
        (b"DXIL", &part),
        (b"PRIV", &[2; 12]),
    ])
}

/// The identity, then `program`, as a stage's code.
pub(super) fn code(program: &[u32]) -> Vec<u8> {
    let mut dwords = identity().to_vec();
    dwords.extend_from_slice(program);
    bytes(&dwords)
}

/// `record` with the dword `value` at `at`.
pub(super) fn put(record: &mut [u8], at: u64, value: u32) {
    let at = at as usize;
    record[at..at + DWORD].copy_from_slice(&value.to_le_bytes());
}

/// `record` with the qword `value` at `at`.
pub(super) fn put_qword(record: &mut [u8], at: u64, value: u64) {
    let at = at as usize;
    record[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

/// The payload offset of whatever follows a record of `record_bytes` and
/// the code `code`.
pub(super) fn after_code(record_bytes: usize, code: &[u8]) -> u64 {
    (RECORD_AT as usize + record_bytes + code.len()) as u64
}

/// A record of `len` bytes whose decoded fields and tables are filled in,
/// for `code`: one row of each table after the code.
pub(super) fn filled_record(len: usize, code: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut record = vec![0; len];
    put(&mut record, USER_SGPRS_AT, 10 << HIGH_HALF_SHIFT);
    put(&mut record, RECORD_STAGE_AT, 0x0002_0105);
    put(&mut record, VGPRS_AT, 0x00d0_0003);
    let tail_at = after_code(len, code);
    put_qword(&mut record, USER_SGPR_TABLE.offset_at, tail_at);
    put(&mut record, USER_SGPR_TABLE.count_at, 1);
    let row_bytes = (TABLE_ROW_DWORDS * DWORD) as u64;
    put_qword(&mut record, SECOND_TABLE.offset_at, tail_at + row_bytes);
    put(&mut record, SECOND_TABLE.count_at, 1);
    let tail = bytes(&[ROW, SECOND_ROW].concat());
    (record, tail)
}

/// As [`filled_record`], its user-SGPR table holding `rows`.
#[cfg(test)]
pub(super) fn record_with_rows(
    len: usize,
    code: &[u8],
    rows: &[[u32; TABLE_ROW_DWORDS]],
) -> (Vec<u8>, Vec<u8>) {
    let (mut record, _) = filled_record(len, code);
    let row_bytes = (TABLE_ROW_DWORDS * DWORD) as u64;
    put(&mut record, USER_SGPR_TABLE.count_at, rows.len() as u32);
    let second_at = after_code(len, code) + rows.len() as u64 * row_bytes;
    put_qword(&mut record, SECOND_TABLE.offset_at, second_at);
    (
        record,
        bytes(&[rows.concat(), SECOND_ROW.to_vec()].concat()),
    )
}

/// A `PSV0` part's data whose runtime info is `size` bytes, holding
/// `threads` where the public layout keeps them when it is long enough.
pub(super) fn psv0(size: u32, threads: [u32; 3]) -> Vec<u8> {
    let mut info = vec![0; PSV0_INFO_WITH_THREADS + DWORD];
    info[PSV0_THREADS_AT..PSV0_INFO_WITH_THREADS].copy_from_slice(&bytes(&threads));
    info.truncate(size as usize);
    [size.to_le_bytes().to_vec(), info].concat()
}

/// A launch word of `user_sgprs` user SGPRs that asks for the group's
/// numbers in x, y and z by the bits of `groups`, from the lowest, and for
/// `threads` of a thread's numbers.
pub(super) fn launch_word(user_sgprs: u32, groups: u32, threads: u32) -> u32 {
    user_sgprs << 1 | groups << 7 | (threads - 1) << 11
}

/// A compute container of `program`, its record filled in, launched with
/// its numbers in x alone, whose `PSV0` part is `psv0`.
pub(super) fn compute_container(program: &[u32], psv0: &[u8]) -> Vec<u8> {
    compute_container_launched(program, psv0, launch_word(10, 1, 1))
}

/// As [`compute_container`], with the launch word `word`.
pub(super) fn compute_container_launched(program: &[u32], psv0: &[u8], word: u32) -> Vec<u8> {
    let code = code(program);
    let (mut record, tail) = filled_record(COMPUTE_RECORD_BYTES, &code);
    put(&mut record, LAUNCH_WORD_AT, word);
    container_with_psv0(
        &fssm_with(&[COMPUTE_TEST_SLOT], &record, &code, &tail),
        psv0,
    )
}

/// The container of compute program `program`, one whole wave a group.
pub fn one_wave_compute(program: &[u32]) -> Vec<u8> {
    compute_container(program, &psv0(PSV0_INFO_SIZE, [64, 1, 1]))
}
