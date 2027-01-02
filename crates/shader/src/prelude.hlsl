// The helpers every lowered program starts with. The translator writes the
// layout constants (LANES, VCC, EXEC ...) above this text and the program's
// cases below it.
//
// A 64-bit value is a uint2: x holds the low dword and y the high one, so a
// lane mask's x is the low wave32 half's lanes and its y the high half's.
// A 32-bit value held in a uint2 has y = 0.
//
// Each function named after an opcode gives what anaconda-wave's table
// entry of that name gives; the two are compared lane by lane in the tests.

// Where the wave's state is (`ld`, `st`) comes before this text: a buffer
// of waves for the compute entry, the invocation's own array for a draw's.
// So do the MEMORY_REGIONS memory regions every wave is given, `memory`,
// `memory1` and on, and their dword readers `memory_load`, `memory1_load`
// and on: read-only for every entry but a compute program's, which writes
// them (lib.rs, READ_MEMORY; compute.rs, written_memory; mesh.rs,
// read_memory). Each holds its region's dwords raw (see state.rs,
// memory_image), so a buffer placed over title memory can be bound.
//
// The launch block (see state.rs, Layout::launch): the scalar head a draw
// launches its wave with, then the tail, which starts with the first
// region's header at LAUNCH_REGION: its base address as a pair, its dwords'
// count. The second region's header, shaped the same, is at LAUNCH_REGION1,
// the third's at LAUNCH_REGION2 and each after it in order from there.
StructuredBuffer<uint> launch : register(t1);
// The second region, `memory1`, is the title region of a draw's first
// descriptor table, whose handle a launch SGPR holds. Its header's count
// is 0 when a wave is given no second region.

// The destination's new value by lane, held until every lane has read.
static uint lane_result[HELD];
// What each lane was sent by ds_permute_b32.
static uint lane_received[HELD];
// A lane load's dwords: dword i of each lane at i * HELD + lane.
static uint lane_loaded[4 * HELD];

uint2 single(uint index)
{
    return uint2(ld(index), 0u);
}

uint2 pair(uint index)
{
    return uint2(ld(index), ld(index + 1u));
}

void store_pair(uint index, uint2 value)
{
    st(index, value.x);
    st(index + 1u, value.y);
}

uint2 is_zero(uint2 value)
{
    return uint2(nonzero(value) ? 0u : 1u, 0u);
}

// Whether `lane` (0..64) is set in a lane mask.
bool lane_bit(uint2 mask, uint lane)
{
    uint bits = lane < HALF_LANES ? mask.x : mask.y;
    return ((bits >> (lane & 31u)) & 1u) != 0u;
}

// The lane mask with only `lane` (0..64) set; also bit `lane` of 64.
uint2 lane_mask(uint lane)
{
    uint bit = 1u << (lane & 31u);
    return lane < HALF_LANES ? uint2(bit, 0u) : uint2(0u, bit);
}

// The buffer the descriptor at SGPR `first`, with word 3 `format`, names:
// its base address as a pair, z 0 when it is not a shape read, 1 for no
// bound and 2 for a bound of w bytes (anaconda_wave::memory::descriptor).
uint4 buffer_shape(uint first, uint format)
{
    uint stride = ld(first + 1u) >> STRIDE_SHIFT;
    uint records = ld(first + 2u);
    uint shape = stride == STRIDE_ONE && records == NO_BOUND && format == RAW_DWORDS ? 1u
        : stride == 0u && format == RAW_BOUNDED ? 2u : 0u;
    return uint4(ld(first), ld(first + 1u) & BASE_HIGH, shape, records);
}

// The buffer a dword lane load reads through the descriptor at SGPR
// `first`, in buffer_shape's form.
uint4 descriptor_base(uint first)
{
    return buffer_shape(first, ld(first + 3u));
}

// The buffer a typed lane load reads through the descriptor at SGPR
// `first`, whatever its channel selects and format
// (anaconda_wave::memory::typed_descriptor).
uint4 typed_base(uint first)
{
    return buffer_shape(first, (ld(first + 3u) & ~TYPED_FIELDS) | (RAW_DWORDS & TYPED_FIELDS));
}

// The buffer a scalar load reads through the descriptor at SGPR `first`
// (anaconda_wave::memory::scalar_descriptor): its base as a pair, z 2 and
// w the bound in bytes, or z 0 when it is not a buffer, swizzles, or
// bounds past a dword of bytes.
uint4 scalar_descriptor(uint first)
{
    uint high = ld(first + 1u);
    uint stride = (high >> STRIDE_SHIFT) & STRIDE_BITS;
    uint records = ld(first + 2u);
    // Both sides of || are evaluated, and a divisor of 0 has no result.
    bool fits = stride == 0u || records <= 0xffffffffu / max(stride, 1u);
    bool read = (high & SWIZZLE_ENABLE) == 0u && (ld(first + 3u) & TYPE_BITS) == 0u && fits;
    uint bound = stride == 0u ? records : records * stride;
    return uint4(ld(first), high & BASE_HIGH, read ? 2u : 0u, bound);
}

// The address of the pointer at SGPR `first`, as a pair, with x of the
// result's third dword 1 when its upper 16 and low 2 bits are clear.
uint3 pointer_base(uint first)
{
    uint2 base = pair(first);
    bool canonical = base.y <= BASE_HIGH && (base.x & 3u) == 0u;
    return uint3(base, canonical ? 1u : 0u);
}

// The pair `a` plus `b`.
uint2 add_pair(uint2 a, uint b)
{
    uint low = a.x + b;
    return uint2(low, a.y + (low < b ? 1u : 0u));
}

// The dword index of `address` in the region whose header is at `header`
// in the launch block, with y 1 when the region gives it and it is
// dword-aligned, else 0 and 0. A uint2 address has no 64-bit arithmetic.
uint2 region_index(uint header, uint2 address)
{
    uint2 base = uint2(launch[header], launch[header + 1u]);
    // A 32-bit address is the first at or after the base with its low
    // half (anaconda_wave::memory::widened): its offset wraps.
    uint low = address.x - base.x;
    uint high = address.y == 0u ? 0u : address.y - base.y - (address.x < base.x ? 1u : 0u);
    uint index = low / 4u;
    bool given = high == 0u && (low & 3u) == 0u && index < launch[header + 2u];
    return given ? uint2(index, 1u) : uint2(0u, 0u);
}

