//! The host-written vertex fetch (design vertex-fetch.md F5, F7): what a
//! fetching vertex wave reads its inputs from, and how.
//!
//! A vertex program given a [`Fetch`] starts with `s_swappc_b64` at dword
//! 0 of its main run, a call to code the console holds and the wave is not
//! given. The interpreter runs the fetch in its place
//! ([`Code::new`](crate::jump::Code::new) takes the fetch and refuses a
//! program with no such call): for each active lane with vertex index `n`
//! it reads each input's used components from the vertex at
//! `address + n * stride` of the buffer the input names and writes them to
//! the input's VGPRs, writes
//! the call's link ([`jump::link`](crate::jump::link)) to its destination
//! pair as a call would, but not as an entry a jump can reach, since the
//! fetch has returned, and goes on at dword 1. A vertex index at or past
//! the last vertex of one of its buffers stops the wave ([`FETCH_RANGE`]), and a dword
//! memory does not give is [`NOT_GIVEN`]. A wave not launched whole with
//! a lane active it was not launched with stops first, with
//! [`LANE_NOT_LAUNCHED`], as a lane instruction does. The shader crate's lowering does
//! the same, bit for bit.
//!
//! A [`Buffer`] is made by [`Buffer::checked`] only, so the range check
//! on a vertex index (`n` below [`Buffer::vertices`]) is never made
//! against a buffer whose stride was not checked, and
//! [`Code::new`](crate::jump::Code::new) refuses an input that is not
//! aligned or ends past the stride: together they keep every byte a
//! vertex's inputs read inside the bound view.
//!
//! A normalised byte is the byte divided by 255, correctly rounded, with
//! byte 0 in x ([`unorm8`]). That is assumed: the console's own
//! conversion is not read on a host run, so it stays counted until a
//! hardware reference exists. The lowering emits [`unorm8_table`] and
//! runs no float arithmetic, so both sides are bit-equal by construction.
//! An unsigned byte ([`Format::Uint8x4`]) is the byte zero-extended,
//! exact on both sides. A half float ([`Format::Float16x4`]) is widened
//! as `v_cvt_f32_f16` widens it, exactly but for what becomes of a NaN,
//! which is that opcode's inference.

use crate::jump::{link_destination, CALL_REGISTER};
use crate::launch::LANE_NOT_LAUNCHED;
use crate::memory::{DWORD_BYTES, NOT_GIVEN};
use crate::vector::widened;
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::Instruction;

/// What a vertex buffer's address and stride must be a multiple of: the
/// fetch reads aligned dwords only (F5).
pub const FETCH_ALIGNMENT: u32 = DWORD_BYTES as u32;

/// The bytes of one 32-bit float component the fetch reads.
pub const FLOAT_BYTES: u32 = DWORD_BYTES as u32;

/// The bytes of one half float component the fetch reads.
pub const HALF_BYTES: u32 = 2;

/// The components of [`Format::Float16x4`].
pub const HALF_COMPONENTS: u8 = 4;

/// The bytes of one normalised 8-bit component the fetch reads.
pub const UNORM8_BYTES: u32 = 1;

/// The components of [`Format::Unorm8x4`].
pub const UNORM8_COMPONENTS: u8 = 4;

/// The values a byte has: the entries of [`unorm8_table`].
pub const UNORM8_VALUES: usize = 1 << u8::BITS;

/// What the interpreter gives a lane whose vertex index is at or past the
/// buffer's last whole vertex. D3D12 reads zeros past a view; what the
/// console does is not known.
pub const FETCH_RANGE: Refusal =
    Refusal::Unestablished("a vertex fetch past the last vertex of its buffer");

/// The largest normalised byte, which is 1.0.
pub const UNORM8_MAX: f32 = u8::MAX as f32;

/// The bit pattern of normalised byte `byte`: the byte divided by 255,
/// as a single float.
pub fn unorm8(byte: u8) -> u32 {
    (f32::from(byte) / UNORM8_MAX).to_bits()
}

/// [`unorm8`] of every byte, by byte: the table the lowering emits.
pub fn unorm8_table() -> [u32; UNORM8_VALUES] {
    std::array::from_fn(|byte| unorm8(byte as u8))
}

/// How an input's components are stored in a vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// `components` 32-bit floats, x first, each fetched as it is.
    Float32 {
        /// How many.
        components: u8,
    },
    /// Four normalised bytes in one dword, x in byte 0 ([`unorm8`]).
    Unorm8x4,
    /// Four unsigned bytes in one dword, x in byte 0, each zero-extended.
    Uint8x4,
    /// Four half floats in two dwords, x in the low word of the first, each
    /// widened to a single float.
    Float16x4,
}

impl Format {
    /// The components a vertex holds.
    pub fn components(self) -> u8 {
        match self {
            Format::Float32 { components } => components,
            Format::Unorm8x4 | Format::Uint8x4 => UNORM8_COMPONENTS,
            Format::Float16x4 => HALF_COMPONENTS,
        }
    }

    /// The bytes a vertex holds.
    pub fn bytes(self) -> u32 {
        match self {
            Format::Float32 { components } => u32::from(components) * FLOAT_BYTES,
            Format::Unorm8x4 | Format::Uint8x4 => u32::from(UNORM8_COMPONENTS) * UNORM8_BYTES,
            Format::Float16x4 => u32::from(HALF_COMPONENTS) * HALF_BYTES,
        }
    }
}

/// One input the fetch writes: each used component `c` of the value at
/// `offset` in a vertex goes to VGPR `first_vgpr + c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Input {
    /// The VGPR of component x.
    pub first_vgpr: u8,
    /// The components the shader uses, x in bit 0. The others are not
    /// written.
    pub used: u8,
    /// How the components are stored.
    pub format: Format,
    /// Where the value starts in a vertex, in bytes.
    pub offset: u32,
    /// Which of the wave's buffers holds it ([`Fetching::buffers`]).
    pub buffer: u8,
}

impl Input {
    /// The used components, x first.
    pub fn used_components(&self) -> impl Iterator<Item = u8> {
        let used = self.used;
        (0..u8::BITS as u8).filter(move |c| used >> c & 1 == 1)
    }

    /// Whether every used component is one the format holds and has a
    /// VGPR.
    pub(crate) fn fits(&self) -> bool {
        self.used_components()
            .all(|c| c < self.format.components() && self.first_vgpr.checked_add(c).is_some())
    }

    /// Whether the value ends inside a vertex of `stride` bytes.
    pub(crate) fn within(&self, stride: u32) -> bool {
        self.offset
            .checked_add(self.format.bytes())
            .is_some_and(|end| end <= stride)
    }
}

/// What a vertex program takes from its fetch: its inputs, and whether v0
/// and v3 hold `SV_VertexID` and `SV_InstanceID`. The interpreter's
/// caller gives v0 and v3 at launch, as it gives every VGPR: v0 the vertex
/// index for every vertex wave, v3 the instance index (0) when
/// `instance_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fetch {
    /// The inputs, in signature order.
    pub inputs: Vec<Input>,
    /// Whether v0 holds `SV_VertexID`.
    pub vertex_id: bool,
    /// Whether v3 holds `SV_InstanceID`.
    pub instance_id: bool,
}

impl Fetch {
    /// How many buffers its inputs name: one at least.
    pub fn buffers(&self) -> usize {
        let named = self
            .inputs
            .iter()
            .map(|input| usize::from(input.buffer) + 1);
        named.max().unwrap_or(1)
    }
}

/// What a fetching vertex wave is launched with: its fetch, the buffers,
/// and each lane's vertex index.
#[derive(Clone, Copy, Debug)]
pub struct Fetching<'a> {
    /// What the program takes.
    pub fetch: &'a Fetch,
    /// Where the vertices are: as many as the fetch names
    /// ([`Fetch::buffers`]).
    pub buffers: &'a [Buffer],
    /// The vertex index of each lane.
    pub vertex_indices: [u32; LANES],
}

/// Why a bound vertex buffer view cannot be fetched from (F7). D3D12
/// would take each of these; the fetch reads aligned dwords inside one
/// vertex, so it refuses them by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferRefusal {
    /// A stride of 0: every vertex would read vertex 0's bytes.
    NoStride,
    /// The address is not a multiple of [`FETCH_ALIGNMENT`].
    Address,
    /// The stride is not a multiple of [`FETCH_ALIGNMENT`].
    Stride,
    /// The inputs read more bytes of a vertex than the stride holds.
    PastStride,
}

/// A vertex buffer the fetch reads: where vertex 0 starts, the bytes from
/// one vertex to the next, and how many whole vertices the view holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    address: u64,
    stride: u32,
    vertices: u32,
}

impl Buffer {
    /// The buffer of the view of `size` bytes at `address` with `stride`,
    /// whose inputs read the first `reads` bytes of each vertex (the
    /// plan's largest offset plus its format's bytes), or why it cannot
    /// be fetched from. Checked in this order: [`BufferRefusal::NoStride`],
    /// [`BufferRefusal::Address`], [`BufferRefusal::Stride`],
    /// [`BufferRefusal::PastStride`].
    pub fn checked(
        address: u64,
        size: u32,
        stride: u32,
        reads: u32,
    ) -> Result<Buffer, BufferRefusal> {
        if stride == 0 {
            return Err(BufferRefusal::NoStride);
        }
        if address % u64::from(FETCH_ALIGNMENT) != 0 {
            return Err(BufferRefusal::Address);
        }
        if stride % FETCH_ALIGNMENT != 0 {
            return Err(BufferRefusal::Stride);
        }
        if reads > stride {
            return Err(BufferRefusal::PastStride);
        }
        Ok(Buffer {
            address,
            stride,
            vertices: size / stride,
        })
    }

    /// The address of vertex 0.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The bytes from one vertex to the next.
    pub fn stride(&self) -> u32 {
        self.stride
    }

    /// The whole vertices the view holds: a vertex index at or past this
    /// is out of range.
    pub fn vertices(&self) -> u32 {
        self.vertices
    }

    /// The buffer a draw from vertex `first` fetches its vertex 0 from:
    /// `first` vertices on, holding the vertices past it (none when
    /// `first` is past the last).
    pub fn from_vertex(self, first: u32) -> Buffer {
        let first = first.min(self.vertices);
        Buffer {
            address: self
                .address
                .saturating_add(u64::from(first) * u64::from(self.stride)),
            vertices: self.vertices - first,
            ..self
        }
    }
}

impl Wave64 {
    /// Runs the fetch of `fetching` in place of the call `inst` at dword
    /// 0, and writes `link` to the call's destination pair. Every value is
    /// read before anything is written, so a refused fetch writes nothing.
    pub(crate) fn fetch(
        &mut self,
        inst: &Instruction,
        fetching: &Fetching,
        link: u64,
    ) -> Result<(), Refusal> {
        let destination = link_destination(inst, CALL_REGISTER)?;
        // Every active lane is fetched, so a wave not launched whole
        // refuses one it was not launched with, as a lane instruction does.
        if self.outside_launched() {
            return Err(LANE_NOT_LAUNCHED);
        }
        let Fetching {
            fetch,
            buffers,
            vertex_indices,
        } = fetching;
        let exec = self.exec;
        let mut fetched = Vec::new();
        for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
            let n = vertex_indices[lane];
            if buffers.iter().any(|buffer| n >= buffer.vertices) {
                return Err(FETCH_RANGE);
            }
            for input in &fetch.inputs {
                let buffer = buffers[usize::from(input.buffer)];
                // A view that wraps past the top of the address space is
                // memory that is not given, where a dword is read there.
                let vertex = buffer
                    .address
                    .checked_add(u64::from(n) * u64::from(buffer.stride));
                let at = vertex.and_then(|vertex| vertex.checked_add(u64::from(input.offset)));
                let dword = |i: u8| {
                    at.and_then(|at| at.checked_add(u64::from(i) * DWORD_BYTES))
                        .and_then(|address| self.memory.dword(address))
                        .ok_or(NOT_GIVEN)
                };
                for c in input.used_components() {
                    let value = match input.format {
                        Format::Float32 { .. } => dword(c)?,
                        Format::Unorm8x4 => unorm8((dword(0)? >> (u32::from(c) * u8::BITS)) as u8),
                        Format::Uint8x4 => {
                            u32::from((dword(0)? >> (u32::from(c) * u8::BITS)) as u8)
                        }
                        Format::Float16x4 => {
                            widened(dword(c / 2)? >> (u32::from(c % 2) * u16::BITS))
                        }
                    };
                    fetched.push((input.first_vgpr + c, lane, value));
                }
            }
        }
        for (reg, lane, value) in fetched {
            self.set_vgpr(reg, lane, value);
        }
        if let Some(dst) = destination {
            self.write(inst, dst, link)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jump::tests::{CALL, LINK_PAIR, RETURN};
    use crate::jump::{link, Code, CODE_NOT_GIVEN};
    use crate::memory::Memory;
    use crate::tests::{pair, program, refusal, ENDPGM, STEP_LIMIT, UNTOUCHED};
    use crate::Error;
    use std::sync::LazyLock;

    /// A dword-aligned address above 4 GiB.
    const ADDRESS: u64 = 0x1_2f2f_0000;

    /// The vertices in the test buffer.
    const VERTICES: u32 = 4;
    /// The floats of the test position.
    const POSITION_COMPONENTS: u8 = 3;
    /// Where each part of a vertex starts: the position, four normalised
    /// bytes, one more float.
    const POSITION: u32 = 0;
    const COLOUR: u32 = POSITION + POSITION_COMPONENTS as u32 * FLOAT_BYTES;
    const EXTRA: u32 = COLOUR + UNORM8_COMPONENTS as u32 * UNORM8_BYTES;
    /// A vertex.
    const STRIDE: u32 = EXTRA + FLOAT_BYTES;
    /// A float's sign and exponent bits, under each test float's
    /// distinct low bits.
    const FLOAT_HIGH: u32 = 0x3f00_0000;
    /// The normalised bytes of each test colour but the last: the
    /// smallest, a middle and the largest.
    const BYTES: [u8; 3] = [0, 128, u8::MAX];
    /// The VGPRs the test inputs start at.
    const POSITION_VGPR: u8 = 4;
    const COLOUR_VGPR: u8 = 7;
    /// The lanes the test waves run, and the vertex each fetches.
    const ACTIVE: u64 = 0b1111;
    const VERTEX_OF_LANE: [u32; 4] = [2, 0, 3, 1];
    /// Every component of a four-component input.
    const XYZW: u8 = 0b1111;

    /// Float component `c` of vertex `n`: a distinct bit pattern.
    fn float(n: u32, c: u32) -> u32 {
        FLOAT_HIGH | n << u8::BITS | c
    }

    /// Normalised byte `c` of vertex `n`.
    fn byte(n: u32, c: u32) -> u8 {
        BYTES.get(c as usize).copied().unwrap_or(n as u8)
    }

    /// The dwords of `vertices` test vertices from [`ADDRESS`].
    fn memory(vertices: u32) -> Memory {
        let vertex = |n| {
            let colour = (0..u32::from(UNORM8_COMPONENTS)).fold(0, |dword, c| {
                dword | u32::from(byte(n, c)) << (u8::BITS * c)
            });
            [float(n, 0), float(n, 1), float(n, 2), colour, float(n, 3)]
        };
        Memory {
            base: ADDRESS,
            dwords: (0..vertices).flat_map(vertex).collect(),
        }
    }

    /// The one buffer of the test vertices.
    static BUFFER: LazyLock<[Buffer; 1]> =
        LazyLock::new(|| [Buffer::checked(ADDRESS, VERTICES * STRIDE, STRIDE, STRIDE).unwrap()]);

    /// The position (x, y, z as `used` says) and the colour.
    fn fetch(used: u8) -> Fetch {
        Fetch {
            inputs: vec![
                Input {
                    first_vgpr: POSITION_VGPR,
                    used,
                    format: Format::Float32 {
                        components: POSITION_COMPONENTS,
                    },
                    offset: POSITION,
                    buffer: 0,
                },
                Input {
                    first_vgpr: COLOUR_VGPR,
                    used: XYZW,
                    format: Format::Unorm8x4,
                    offset: COLOUR,
                    buffer: 0,
                },
            ],
            vertex_id: true,
            instance_id: false,
        }
    }

    /// Lane `l` fetches `VERTEX_OF_LANE[l]`; the other lanes vertex 0.
    fn fetching(fetch: &Fetch) -> Fetching<'_> {
        let mut vertex_indices = [0; LANES];
        vertex_indices[..VERTEX_OF_LANE.len()].copy_from_slice(&VERTEX_OF_LANE);
        Fetching {
            fetch,
            buffers: &*BUFFER,
            vertex_indices,
        }
    }

    /// A wave with the test lanes active, the test vertices in memory and
    /// every VGPR and the link pair untouched.
    fn wave() -> Wave64 {
        let mut wave = Wave64::new();
        wave.exec = ACTIVE;
        wave.memory = memory(VERTICES);
        for reg in 0..=u8::MAX {
            for lane in 0..LANES {
                wave.set_vgpr(reg, lane, UNTOUCHED);
            }
        }
        wave.sgprs[LINK_PAIR] = UNTOUCHED;
        wave.sgprs[LINK_PAIR + 1] = UNTOUCHED;
        wave
    }

    fn run(wave: &mut Wave64, main: &[u32], fetching: Fetching) -> Result<u64, Error> {
        let code = Code::new(main, Vec::new(), Some(fetching)).unwrap();
        wave.run_code(&code, STEP_LIMIT)
    }

    /// Whether VGPRs `regs` of every lane but the fetching ones are
    /// untouched.
    fn untouched(wave: &Wave64, regs: std::ops::RangeInclusive<u8>, lanes: u64) -> bool {
        regs.into_iter()
            .all(|reg| (0..LANES).all(|l| lanes >> l & 1 == 1 || wave.vgpr(reg, l) == UNTOUCHED))
    }

    #[test]
    fn each_format_is_fetched_for_each_active_lane() {
        let (mut wave, fetch) = (wave(), fetch(0b111));
        let main = program(&[CALL, ENDPGM]);
        assert_eq!(run(&mut wave, &main, fetching(&fetch)), Ok(2));
        for (lane, &n) in VERTEX_OF_LANE.iter().enumerate() {
            for c in 0..u32::from(POSITION_COMPONENTS) {
                assert_eq!(wave.vgpr(POSITION_VGPR + c as u8, lane), float(n, c));
            }
            for c in 0..u32::from(UNORM8_COMPONENTS) {
                let want = unorm8(byte(n, c));
                assert_eq!(wave.vgpr(COLOUR_VGPR + c as u8, lane), want);
            }
        }
        // Inactive lanes, and the VGPRs around the inputs, keep theirs.
        assert!(untouched(&wave, 0..=u8::MAX, ACTIVE));
        assert!(untouched(&wave, 0..=POSITION_VGPR - 1, 0));
        assert!(untouched(
            &wave,
            COLOUR_VGPR + UNORM8_COMPONENTS..=u8::MAX,
            0
        ));
        assert_eq!(pair(&wave, LINK_PAIR), link(0, 1));
    }

    #[test]
    fn unsigned_bytes_are_zero_extended() {
        let mut fetch = fetch(0b111);
        fetch.inputs[1].format = Format::Uint8x4;
        let mut wave = wave();
        let main = program(&[CALL, ENDPGM]);
        assert_eq!(run(&mut wave, &main, fetching(&fetch)), Ok(2));
        for (lane, &n) in VERTEX_OF_LANE.iter().enumerate() {
            for c in 0..u32::from(UNORM8_COMPONENTS) {
                let want = u32::from(byte(n, c));
                assert_eq!(wave.vgpr(COLOUR_VGPR + c as u8, lane), want);
            }
        }
    }

    /// Four half floats in two dwords: 1.0 and -2.0, then the smallest
    /// denormal and a NaN of the smallest payload. Four single floats beside
    /// them are fetched as they are.
    #[test]
    fn half_floats_are_widened_and_four_floats_fetched() {
        const HALVES: [u32; 2] = [0xc000_3c00, 0x7c01_0001];
        const WIDE: [u32; 4] = [0x3f80_0000, 0xc000_0000, 0x3380_0000, 0x7fc0_2000];
        const FLOATS: [u32; 4] = [1, 2, 3, 4];
        const HALVES_AT: u32 = FLOATS.len() as u32 * FLOAT_BYTES;
        let input = |first_vgpr, used, format, offset| Input {
            first_vgpr,
            used,
            format,
            offset,
            buffer: 0,
        };
        let floats = Format::Float32 { components: 4 };
        let of = |used| Fetch {
            inputs: vec![
                input(POSITION_VGPR, XYZW, floats, 0),
                input(POSITION_VGPR + 4, used, Format::Float16x4, HALVES_AT),
            ],
            vertex_id: true,
            instance_id: false,
        };
        let stride = HALVES_AT + HALVES.len() as u32 * FLOAT_BYTES;
        let main = program(&[CALL, ENDPGM]);
        // With y and z unused, too: each half by its own place.
        for used in [XYZW, 0b1001] {
            let (mut wave, fetch) = (wave(), of(used));
            wave.exec = 1;
            wave.memory.dwords = [&FLOATS[..], &HALVES].concat();
            let fetching = Fetching {
                fetch: &fetch,
                buffers: &[Buffer::checked(ADDRESS, stride, stride, stride).unwrap()],
                vertex_indices: [0; LANES],
            };
            assert_eq!(run(&mut wave, &main, fetching), Ok(2));
            for c in 0..HALF_COMPONENTS {
                let at = usize::from(c);
                assert_eq!(wave.vgpr(POSITION_VGPR + c, 0), FLOATS[at]);
                let want = if used >> c & 1 == 1 {
                    WIDE[at]
                } else {
                    UNTOUCHED
                };
                assert_eq!(wave.vgpr(POSITION_VGPR + 4 + c, 0), want, "{c}");
            }
        }
        let halves = of(XYZW).inputs[1];
        assert!(halves.within(stride) && !halves.within(stride - 1));
    }

    #[test]
    fn unused_components_are_not_written() {
        let (mut wave, fetch) = (wave(), fetch(0b101));
        let main = program(&[CALL, ENDPGM]);
        assert_eq!(run(&mut wave, &main, fetching(&fetch)), Ok(2));
        let (n, y) = (VERTEX_OF_LANE[0], POSITION_VGPR + 1);
        assert_eq!(wave.vgpr(POSITION_VGPR, 0), float(n, 0));
        assert_eq!(wave.vgpr(y + 1, 0), float(n, 2));
        assert!(untouched(&wave, y..=y, 0));
        // The float after the colour is in the vertex but no input's.
        let extra = Fetch {
            inputs: vec![Input {
                first_vgpr: POSITION_VGPR,
                used: 0b1,
                format: Format::Float32 { components: 1 },
                offset: EXTRA,
                buffer: 0,
            }],
            ..fetch
        };
        let mut wave = self::wave();
        assert_eq!(run(&mut wave, &main, fetching(&extra)), Ok(2));
        assert_eq!(wave.vgpr(POSITION_VGPR, 0), float(n, 3));
        assert!(untouched(&wave, y..=u8::MAX, 0));
    }

    #[test]
    fn a_vertex_past_the_buffer_stops_and_writes_nothing() {
        // Memory holds a vertex past the view, so only the check stops it.
        let (mut wave, fetch) = (wave(), fetch(0b111));
        wave.memory = memory(VERTICES + 1);
        let mut past = fetching(&fetch);
        past.vertex_indices[1] = VERTICES;
        let main = program(&[CALL, ENDPGM]);
        assert_eq!(refusal(run(&mut wave, &main, past)), FETCH_RANGE);
        assert!(untouched(&wave, 0..=u8::MAX, 0));
        assert_eq!(wave.sgprs[LINK_PAIR], UNTOUCHED);
        // The last vertex is in range.
        past.vertex_indices[1] = VERTICES - 1;
        assert_eq!(run(&mut wave, &main, past), Ok(2));
    }

    /// The colour from the test vertices, a float of each from a second
    /// buffer behind them, of another stride. Memory holds every vertex in
    /// both, and each buffer's view the first of them `vertices` says.
    fn of_two(vertices: [u32; 2]) -> (Fetch, [Buffer; 2], Memory) {
        const STRIDE1: u32 = 3 * FLOAT_BYTES;
        let mut fetch = fetch(0b1);
        fetch.inputs[0] = Input {
            format: Format::Float32 { components: 1 },
            offset: FLOAT_BYTES,
            buffer: 1,
            ..fetch.inputs[0]
        };
        let mut memory = memory(VERTICES);
        let behind = ADDRESS + u64::from(VERTICES * STRIDE);
        let of_vertex = |n| [UNTOUCHED, float(n, 7), UNTOUCHED];
        memory.dwords.extend((0..VERTICES).flat_map(of_vertex));
        let view = |address, n: usize, stride| {
            Buffer::checked(address, vertices[n] * stride, stride, stride).unwrap()
        };
        let buffers = [view(ADDRESS, 0, STRIDE), view(behind, 1, STRIDE1)];
        (fetch, buffers, memory)
    }

    #[test]
    fn each_input_is_read_from_its_own_buffer() {
        let (fetch, buffers, memory) = of_two([VERTICES; 2]);
        assert_eq!(fetch.buffers(), 2);
        let given = Fetching {
            buffers: &buffers,
            ..fetching(&fetch)
        };
        let mut wave = Wave64 { memory, ..wave() };
        let main = program(&[CALL, ENDPGM]);
        assert_eq!(run(&mut wave, &main, given), Ok(2));
        for (lane, &n) in VERTEX_OF_LANE.iter().enumerate() {
            assert_eq!(wave.vgpr(POSITION_VGPR, lane), float(n, 7));
            let want = f32::from(byte(n, 1)) / f32::from(u8::MAX);
            assert_eq!(wave.vgpr(COLOUR_VGPR + 1, lane), want.to_bits());
        }
    }

    #[test]
    fn a_vertex_past_either_buffer_stops() {
        let main = program(&[CALL, ENDPGM]);
        for vertices in [[VERTICES - 1, VERTICES], [VERTICES, VERTICES - 1]] {
            let (fetch, buffers, memory) = of_two(vertices);
            let given = Fetching {
                buffers: &buffers,
                ..fetching(&fetch)
            };
            let mut wave = Wave64 { memory, ..wave() };
            let stopped = refusal(run(&mut wave, &main, given));
            assert_eq!(stopped, FETCH_RANGE, "{vertices:?}");
            assert!(untouched(&wave, 0..=u8::MAX, 0));
        }
    }

    #[test]
    fn a_fetch_is_given_the_buffers_it_names_and_held_to_each_ones_stride() {
        let (fetch, buffers, _) = of_two([VERTICES; 2]);
        let main = program(&[CALL, ENDPGM]);
        let refused = |fetch: &Fetch, buffers: &[Buffer]| {
            let given = Fetching {
                buffers,
                ..fetching(fetch)
            };
            Code::new(&main, Vec::new(), Some(given)).err()
        };
        assert_eq!(refused(&fetch, &buffers), None);
        let other = Some(Error::Code("a fetch given another number of buffers"));
        assert_eq!(refused(&fetch, &buffers[..1]), other);
        assert_eq!(
            refused(&fetch, &[buffers[0], buffers[1], buffers[1]]),
            other
        );
        assert_eq!(refused(&fetch, &[]), other);
        // The colour's offset is in the first buffer's stride alone.
        let mut swapped = fetch.clone();
        swapped.inputs[1].buffer = 1;
        let past = Some(Error::Code("a fetch input that ends past the stride"));
        assert_eq!(refused(&swapped, &buffers), past);
    }

    #[test]
    fn a_dword_memory_does_not_give_stops_and_writes_nothing() {
        let (mut wave, fetch) = (wave(), fetch(0b111));
        wave.memory = memory(VERTICES - 1);
        let main = program(&[CALL, ENDPGM]);
        assert_eq!(refusal(run(&mut wave, &main, fetching(&fetch))), NOT_GIVEN);
        assert!(untouched(&wave, 0..=u8::MAX, 0));
        assert_eq!(wave.sgprs[LINK_PAIR], UNTOUCHED);
    }

    #[test]
    fn the_link_is_written_but_is_no_entry() {
        let (mut wave, fetch) = (wave(), fetch(0b111));
        let main = program(&[CALL, RETURN]);
        let ran = run(&mut wave, &main, fetching(&fetch));
        assert!(matches!(
            ran,
            Err(Error::Refused {
                offset: 1,
                refusal: CODE_NOT_GIVEN,
                ..
            })
        ));
        assert_eq!(pair(&wave, LINK_PAIR), link(0, 1));
    }

    #[test]
    fn a_fetch_is_refused_where_it_cannot_run() {
        let fetch = fetch(0b111);
        let refused =
            |main: &[u32], fetch: &Fetch| Code::new(main, Vec::new(), Some(fetching(fetch))).err();
        assert_eq!(
            refused(&program(&[ENDPGM]), &fetch),
            Some(Error::Code(
                "a fetch on a main run that does not start with a call"
            ))
        );
        assert_eq!(
            refused(&program(&[RETURN, CALL, ENDPGM]), &fetch),
            Some(Error::Code(
                "a fetch on a main run that does not start with a call"
            ))
        );
        let main = program(&[CALL, ENDPGM]);
        let misfit = Some(Error::Code(
            "a fetch input with a component its format lacks or past the last VGPR",
        ));
        let with = |first_vgpr, used| Fetch {
            inputs: vec![Input {
                first_vgpr,
                used,
                format: Format::Float32 {
                    components: POSITION_COMPONENTS,
                },
                offset: POSITION,
                buffer: 0,
            }],
            ..fetch.clone()
        };
        assert_eq!(refused(&main, &with(0, 0b1000)), misfit);
        assert_eq!(refused(&main, &with(u8::MAX - 1, 0b111)), misfit);
        assert!(refused(&main, &with(u8::MAX - 2, 0b111)).is_none());
        let at = |offset, format| Fetch {
            inputs: vec![Input {
                first_vgpr: POSITION_VGPR,
                used: 0b1,
                format,
                offset,
                buffer: 0,
            }],
            ..fetch.clone()
        };
        let one = Format::Float32 { components: 1 };
        assert_eq!(
            refused(&main, &at(EXTRA + UNORM8_BYTES, one)),
            Some(Error::Code("a fetch input at an unaligned offset"))
        );
        // A position at the extra float reads the next vertex's bytes.
        let past = Some(Error::Code("a fetch input that ends past the stride"));
        let position = Format::Float32 {
            components: POSITION_COMPONENTS,
        };
        assert_eq!(refused(&main, &at(EXTRA, position)), past);
        assert_eq!(refused(&main, &at(u32::MAX - 3, one)), past);
        assert!(refused(&main, &at(EXTRA, one)).is_none());
        assert!(refused(&main, &at(COLOUR, Format::Unorm8x4)).is_none());
    }

    #[test]
    fn a_view_that_wraps_the_address_space_is_not_given() {
        // Vertex 1 starts past the top of the address space.
        let address = u64::MAX - u64::from(FETCH_ALIGNMENT - 1);
        let buffers = [Buffer::checked(address, 2 * STRIDE, STRIDE, STRIDE).unwrap()];
        let (mut wave, fetch) = (wave(), fetch(0b111));
        let mut wrapping = fetching(&fetch);
        wrapping.buffers = &buffers;
        wrapping.vertex_indices[0] = 1;
        let main = program(&[CALL, ENDPGM]);
        assert_eq!(refusal(run(&mut wave, &main, wrapping)), NOT_GIVEN);
        assert!(untouched(&wave, 0..=u8::MAX, 0));
        // With no dword read, as the lowering does: no input, nothing used.
        for inputs in [
            Vec::new(),
            vec![Input {
                used: 0,
                ..fetch.inputs[0]
            }],
        ] {
            let unread = Fetch {
                inputs,
                ..fetch.clone()
            };
            let mut wrapping = fetching(&unread);
            wrapping.buffers = &buffers;
            wrapping.vertex_indices[0] = 1;
            let mut lane_0 = self::wave();
            lane_0.exec = 1;
            assert_eq!(run(&mut lane_0, &main, wrapping), Ok(2));
        }
    }

    #[test]
    fn a_lane_active_that_was_not_launched_stops_the_fetch() {
        let fetch = fetch(0b111);
        let main = program(&[CALL, ENDPGM]);
        let mut alone = wave().alone(0);
        alone.exec |= 1 << 1;
        let ran = run(&mut alone, &main, fetching(&fetch));
        assert_eq!(refusal(ran), LANE_NOT_LAUNCHED);
        assert!(untouched(&alone, 0..=u8::MAX, !1), "lane 0 is not written");
        // Lane 0 alone is fetched.
        let mut alone = wave().alone(0);
        assert_eq!(run(&mut alone, &main, fetching(&fetch)), Ok(2));
    }

    #[test]
    fn a_normalised_byte_is_the_byte_over_255() {
        let table = unorm8_table();
        assert_eq!(table[0], 0.0f32.to_bits());
        assert_eq!(table[usize::from(u8::MAX)], 1.0f32.to_bits());
        // 128 / 255 = 0.50196..., correctly rounded.
        assert_eq!(table[128], 0x3f00_8081);
        assert!((0..=u8::MAX).all(|b| table[usize::from(b)] == unorm8(b)));
    }

    #[test]
    fn the_last_vertex_read_lies_inside_the_view() {
        // (size, stride, reads): whole vertices, a partial vertex left
        // over, a stride wider than the reads, and a view under a vertex.
        for (size, stride, reads) in [(4080, 24, 24), (4090, 24, 24), (64, 16, 12), (20, 24, 24)] {
            let buffer = Buffer::checked(ADDRESS, size, stride, reads).unwrap();
            assert_eq!(buffer.address(), ADDRESS);
            assert_eq!(buffer.stride(), stride);
            let end = ADDRESS + u64::from(size);
            let vertex = |n: u32| buffer.address() + u64::from(n) * u64::from(buffer.stride());
            if let Some(last) = buffer.vertices().checked_sub(1) {
                assert!(vertex(last) + u64::from(reads) <= end, "{size} {stride}");
            }
            // The first index out of range would read past the view.
            assert!(
                vertex(buffer.vertices()) + u64::from(reads) > end,
                "{size} {stride}"
            );
        }
        assert_eq!(
            Buffer::checked(ADDRESS, 4080, 24, 24).unwrap().vertices(),
            170
        );
        // A draw from vertex 1 fetches its vertex 0 one stride on.
        let four = Buffer::checked(ADDRESS, 64, 16, 16).unwrap();
        let on = four.from_vertex(1);
        assert_eq!(
            (on.address(), on.stride(), on.vertices()),
            (ADDRESS + 16, 16, 3)
        );
        assert_eq!(four.from_vertex(9).vertices(), 0, "past the last");
        assert_eq!(four.from_vertex(0), four);
    }

    #[test]
    fn a_stride_of_0_is_refused() {
        assert_eq!(
            Buffer::checked(ADDRESS, 4080, 0, 0),
            Err(BufferRefusal::NoStride)
        );
    }

    #[test]
    fn an_unaligned_address_or_stride_is_refused() {
        assert_eq!(
            Buffer::checked(ADDRESS + 2, 4080, 24, 24),
            Err(BufferRefusal::Address)
        );
        assert_eq!(
            Buffer::checked(ADDRESS, 4080, 26, 24),
            Err(BufferRefusal::Stride)
        );
    }

    #[test]
    fn inputs_reading_past_the_stride_are_refused() {
        assert_eq!(
            Buffer::checked(ADDRESS, 4080, 20, 24),
            Err(BufferRefusal::PastStride)
        );
        assert!(Buffer::checked(ADDRESS, 4080, 24, 24).is_ok());
    }
}
