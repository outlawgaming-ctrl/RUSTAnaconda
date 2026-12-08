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
// So do the two memory regions every wave is given, `memory` and
// `memory1`, and their dword readers `memory_load` and `memory1_load`:
// read-only for every entry but a compute program's, which writes them
// (lib.rs, READ_MEMORY and WRITTEN_MEMORY). A compute program's waves are
// given a third, `memory2` (`memory2_load`); MEMORY_REGIONS says how many
// a wave is given. Each holds its region's dwords
// raw (see state.rs, memory_image), so a buffer placed over title memory
// can be bound.
//
// The launch block (see state.rs, Layout::launch): the scalar head a draw
// launches its wave with, then the tail, which starts with the first
// region's header at LAUNCH_REGION: its base address as a pair, its dwords'
// count. The second region's header, shaped the same, is at LAUNCH_REGION1,
// and a compute program's third region's at LAUNCH_REGION2.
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
    bool read = (high & SWIZZLE_ENABLE) == 0u && (ld(first + 3u) & TYPE_BITS) == 0u
        && (stride == 0u || records <= 0xffffffffu / stride);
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

// The index of `address` in the third region, as region_index gives it:
// none for a wave given two regions, whose block holds no third header.
uint2 third_index(uint2 address)
{
    return MEMORY_REGIONS > 2u ? region_index(LAUNCH_REGION2, address) : uint2(0u, 0u);
}

// The dword of the memory at `address`, with y 1 when it is given and
// dword-aligned, else 0 and 0: from the first region that gives it.
uint2 mem_dword(uint2 address)
{
    uint2 first = region_index(LAUNCH_REGION, address);
    uint2 second = region_index(LAUNCH_REGION1, address);
    uint2 third = third_index(address);
    // A root view has no bounds, and the compiler may run both sides of a
    // branch, so each read stays inside its region (index 0 when not
    // given).
    uint value = first.y != 0u ? memory_load(first.x) : second.y != 0u ? memory1_load(second.x) : memory2_load(third.x);
    bool given = (first.y | second.y | third.y) != 0u;
    return given ? uint2(value, 1u) : uint2(0u, 0u);
}

// Where a write puts the dword at `address`: x its index in its region and
// y the region, PLACE_FIRST, PLACE_SECOND or PLACE_THIRD (the first that
// gives it, as mem_dword reads it), or y PLACE_NOT_GIVEN.
uint2 mem_place(uint2 address)
{
    uint2 first = region_index(LAUNCH_REGION, address);
    uint2 second = region_index(LAUNCH_REGION1, address);
    uint2 third = third_index(address);
    uint2 place = third.y != 0u ? uint2(third.x, PLACE_THIRD) : uint2(0u, PLACE_NOT_GIVEN);
    place = second.y != 0u ? uint2(second.x, PLACE_SECOND) : place;
    return first.y != 0u ? uint2(first.x, PLACE_FIRST) : place;
}

// Whether the `bytes` bytes at byte `at` (a pair) of buffer `buffer`
// (buffer_shape's form) lie wholly within its bound.
bool buffer_holds(uint4 buffer, uint2 at, uint bytes)
{
    return buffer.z == 1u
        || (at.y == 0u && at.x <= buffer.w && buffer.w - at.x >= bytes);
}

// Whether the dword at byte `at` (a pair) of a scalar load's buffer
// `buffer` (scalar_descriptor's form) lies wholly at or past its bound:
// it reads 0 and forms no address (anaconda_wave::memory::
// Buffer::scalar_dword_at). An offset of 4 GiB or more is not.
bool buffer_past(uint4 buffer, uint2 at)
{
    return buffer.z == 2u && at.y == 0u && at.x >= buffer.w;
}

// The address of byte `at` (a pair) from `base` (a pair).
uint2 byte_address(uint2 base, uint2 at)
{
    uint2 address = add_pair(base, at.x);
    address.y += at.y;
    return address;
}

// The dword at byte `at` (a pair) of buffer `buffer` (buffer_shape's
// form), with y 1 when it lies wholly within the bound and the memory
// gives it, else 0 and 0.
uint2 buffer_dword(uint4 buffer, uint2 at)
{
    uint2 loaded = mem_dword(byte_address(buffer.xy, at));
    return buffer_holds(buffer, at, DWORD_BYTES) ? loaded : uint2(0u, 0u);
}

// Where a write puts the dword at byte `at` (a pair) of buffer `buffer`
// (buffer_shape's form): mem_place's, PLACE_NOT_GIVEN past the bound.
uint2 buffer_place(uint4 buffer, uint2 at)
{
    uint2 place = mem_place(byte_address(buffer.xy, at));
    return buffer_holds(buffer, at, DWORD_BYTES) ? place : uint2(0u, PLACE_NOT_GIVEN);
}

// Why an indexed lane load does not read through the descriptor at SGPR
// `first`, numbered as its refusal (the REFUSED_ constants, from
// emit.rs's INDEXED_REFUSALS); 0 when it reads
// (anaconda_wave::memory::indexed).
uint indexed_refusal(uint first)
{
    uint high = ld(first + 1u);
    uint format = ld(first + 3u);
    uint mode = (format & OOB_SELECT_BITS) >> OOB_SELECT_SHIFT;
    bool strided = ((high >> STRIDE_SHIFT) & STRIDE_BITS) != 0u;
    bool checked = mode == OOB_SELECT_WITH_OFFSET || mode == OOB_SELECT_STRUCTURED
        || (mode == OOB_SELECT_RAW && !strided);
    return (format & TYPE_BITS) != 0u ? REFUSED_NOT_BUFFER
        : (high & SWIZZLE_ENABLE) != 0u ? REFUSED_SWIZZLED
        : (format & ADD_TID_ENABLE) != 0u ? REFUSED_ADD_TID
        : checked ? 0u : REFUSED_OOB_MODE;
}

// Bits in half a dword.
static const uint HALF_DWORD_BITS = 16u;

// `a` times a stride below 2^14 (STRIDE_BITS), as a pair: two products of
// half of `a` each, as a uint has no 64-bit product.
uint2 times_stride(uint a, uint stride)
{
    uint high = (a >> HALF_DWORD_BITS) * stride;
    uint low = (a & ((1u << HALF_DWORD_BITS) - 1u)) * stride;
    return add_pair(uint2(high << HALF_DWORD_BITS, high >> HALF_DWORD_BITS), low);
}

// What indexed_dword's y gives for an out-of-range dword it does not read
// as 0: its channel select is 1, or (OOB_SELECT 3) it straddles
// num_records bytes.
static const uint LOADED_SELECTS_ONE = 2u;
static const uint LOADED_STRADDLES = 3u;

// How indexed_at finds a dword: in range, out of range, or (OOB_SELECT 3)
// out of range and straddling num_records bytes.
static const uint RANGE_IN = 0u;
static const uint RANGE_OUT = 1u;
static const uint RANGE_STRADDLES = 2u;

// The dword at byte `offset` (a pair) of record `index` of the buffer at
// SGPR `first`: its address as xy, and z RANGE_IN, RANGE_OUT or
// RANGE_STRADDLES (anaconda_wave::memory::Indexed::dword). A load and a
// write both place a dword by this.
uint3 indexed_at(uint first, uint index, uint2 offset)
{
    uint high = ld(first + 1u);
    uint stride = (high >> STRIDE_SHIFT) & STRIDE_BITS;
    uint records = ld(first + 2u);
    uint mode = (ld(first + 3u) & OOB_SELECT_BITS) >> OOB_SELECT_SHIFT;
    bool past_stride = offset.y != 0u || offset.x >= stride;
    bool past_bytes = offset.y != 0u || offset.x > records || records - offset.x < DWORD_BYTES;
    bool out_of_range = mode == OOB_SELECT_RAW ? past_bytes
        : index >= records || (mode == OOB_SELECT_WITH_OFFSET && past_stride);
    uint2 at = add_pair(times_stride(index, stride), offset.x);
    at.y += offset.y;
    bool straddles = mode == OOB_SELECT_RAW && offset.y == 0u && offset.x < records;
    uint range = !out_of_range ? RANGE_IN : straddles ? RANGE_STRADDLES : RANGE_OUT;
    return uint3(byte_address(uint2(ld(first), high & BASE_HIGH), at), range);
}

// Dword `i` of an indexed lane load, at byte `offset` (a pair) of record
// `index` of the buffer at SGPR `first`: y 1 when it is read, 0 when the
// memory does not give it, LOADED_STRADDLES or LOADED_SELECTS_ONE when it
// is out of range and refused; an out-of-range dword otherwise reads 0
// (anaconda_wave::memory::Indexed).
uint2 indexed_dword(uint first, uint index, uint2 offset, uint i)
{
    uint3 at = indexed_at(first, index, offset);
    uint2 loaded = mem_dword(at.xy);
    bool one = ((ld(first + 3u) >> (i * SELECT_BITS)) & SELECT_MASK) == SELECT_ONE;
    uint refused_y = at.z == RANGE_STRADDLES ? LOADED_STRADDLES : one ? LOADED_SELECTS_ONE : 1u;
    return at.z == RANGE_IN ? loaded : uint2(0u, refused_y);
}

// Where a write puts the dword at byte `offset` (a pair) of record `index`
// of the buffer at SGPR `first`: mem_place's when in range, else y
// PLACE_DROPPED (not written) or PLACE_STRADDLES (refused).
uint2 indexed_place(uint first, uint index, uint2 offset)
{
    uint3 at = indexed_at(first, index, offset);
    uint2 place = mem_place(at.xy);
    uint2 outside = uint2(0u, at.z == RANGE_STRADDLES ? PLACE_STRADDLES : PLACE_DROPPED);
    return at.z == RANGE_IN ? place : outside;
}

// A typed format's facts (lib.rs, `typed_facts`; TYPED_FACTS by
// number): 0 when the format is not read, else its channel bytes' log2
// in bits 1:0, its channels in TYPED_CHANNELS_SHIFT and its number
// (TYPED_UNORM ...) in TYPED_NUMBER_SHIFT.
static const uint TYPED_FIELD_MASK = 7u;

// Bytes of a channel of typed format `facts`.
uint typed_channel_bytes(uint facts)
{
    uint size_log = facts & TYPED_SIZE_LOG;
    return size_log == 0u ? 1u : size_log == 1u ? 2u : 4u;
}

// Channels of an element of typed format `facts`.
uint typed_channels(uint facts)
{
    return (facts >> TYPED_CHANNELS_SHIFT) & TYPED_FIELD_MASK;
}

// Whether channel select `select` gives a dword of format `facts`: 0, 1
// or one of its channels (anaconda_wave::memory::Typed::check_selects).
bool select_fits(uint select, uint facts)
{
    return select == SELECT_ZERO || select == SELECT_ONE
        || (select >= SELECT_X && select - SELECT_X < typed_channels(facts));
}

// `c` shifted left until it is at least `limit / 2` (a power of 2, `c` not
// 0 and below it), and the shift, by constant shifts only.
uint2 normalised(uint c, uint limit)
{
    uint shift = 0u;
    bool by8 = c < (limit >> 8u);
    c = by8 ? c << 8u : c;
    shift += by8 ? 8u : 0u;
    bool by4 = c < (limit >> 4u);
    c = by4 ? c << 4u : c;
    shift += by4 ? 4u : 0u;
    bool by2 = c < (limit >> 2u);
    c = by2 ? c << 2u : c;
    shift += by2 ? 2u : 0u;
    bool by1 = c < (limit >> 1u);
    c = by1 ? c << 1u : c;
    shift += by1 ? 1u : 0u;
    return uint2(c, shift);
}

// The guard bit's place in a 32-bit window whose top bit is the leading
// 1: below the 24 bits a single float keeps (the leading 1 and its
// fraction).
static const uint WINDOW_GUARD_BITS = 32u - (FLOAT_FRACTION_BITS + 1u) - 1u;

// c / (limit - 1) as a single float's bits, rounded to nearest, for
// 0 < c < limit - 1 and `limit` 2^m with m 7, 8, 15 or 16
// (anaconda_wave::memory's `quotient`). The quotient's binary digits are
// c's m digits repeated, so once c is normalised its first 32 are known
// without a division, and as they repeat no tie is possible: it rounds
// up exactly when the digit after the 24 kept is 1.
uint norm_quotient(uint c, uint limit)
{
    uint2 n = normalised(c, limit);
    uint d = n.x;
    uint window = limit == 0x80u ? (d << 25u) | (d << 18u) | (d << 11u) | (d << 4u) | (d >> 3u)
        : limit == 0x100u ? d * 0x01010101u
        : limit == 0x8000u ? (d << 17u) | (d << 2u) | (d >> 13u)
        : d * 0x00010001u;
    uint exponent = FLOAT_BIAS - 1u - n.y;
    uint significand = window >> (WINDOW_GUARD_BITS + 1u);
    uint guard = (window >> WINDOW_GUARD_BITS) & 1u;
    return (exponent << FLOAT_FRACTION_BITS) + significand - FLOAT_MIN_NORMAL + guard;
}

// A half float's fields.
static const uint HALF_SIGN = 0x8000u;
static const uint HALF_FRACTION_BITS = 10u;
static const uint HALF_FRACTION = (1u << HALF_FRACTION_BITS) - 1u;
static const uint HALF_EXPONENT = 0x1fu;
// A single float's exponent field less a half float's, for one value.
static const uint HALF_TO_FLOAT_BIAS = 112u;
// What normalised shifts a subnormal half's fraction below.
static const uint HALF_NORMAL_LIMIT = 1u << (HALF_FRACTION_BITS + 1u);

// The single float of half float `raw`, exact: a subnormal one is
// normalised (anaconda_wave::memory's `widened_half`). A NaN gives an
// infinity here; typed_channel refuses it.
uint widened_half(uint raw)
{
    uint exponent = (raw >> HALF_FRACTION_BITS) & HALF_EXPONENT;
    uint fraction = raw & HALF_FRACTION;
    uint sign = (raw & HALF_SIGN) << HALF_DWORD_BITS;
    uint2 n = normalised(fraction, HALF_NORMAL_LIMIT);
    bool subnormal = exponent == 0u;
    // A subnormal is a normal of exponent field 1 less the shift.
    uint field = subnormal ? 1u - n.y : exponent;
    uint kept = subnormal ? n.x & HALF_FRACTION : fraction;
    uint finite = sign | ((field + HALF_TO_FLOAT_BIAS) << FLOAT_FRACTION_BITS)
        | (kept << (FLOAT_FRACTION_BITS - HALF_FRACTION_BITS));
    return exponent == HALF_EXPONENT ? sign | FLOAT_INFINITY
        : subnormal && fraction == 0u ? sign : finite;
}

// The dword typed format `facts` makes of channel bits `raw`, with y 1,
// or y 0 for a 16-bit float NaN (anaconda_wave::memory::Typed::channel).
uint2 typed_channel(uint raw, uint facts)
{
    bool wide = (facts & TYPED_SIZE_LOG) == 2u;
    uint number = (facts >> TYPED_NUMBER_SHIFT) & TYPED_FIELD_MASK;
    uint sign = (facts & TYPED_SIZE_LOG) == 0u ? 0x80u : HALF_SIGN;
    uint ones = sign * 2u - 1u;
    uint unsigned_norm = raw == 0u ? 0u : raw == ones ? FLOAT_ONE : norm_quotient(raw, sign * 2u);
    bool negative = (raw & sign) != 0u;
    uint magnitude = negative ? sign * 2u - raw : raw;
    uint signed_norm = (magnitude == 0u ? 0u : magnitude >= sign - 1u ? FLOAT_ONE : norm_quotient(magnitude, sign))
        | (negative ? FLOAT_SIGN : 0u);
    bool is_nan = ((raw >> HALF_FRACTION_BITS) & HALF_EXPONENT) == HALF_EXPONENT && (raw & HALF_FRACTION) != 0u;
    uint value = number == TYPED_UINT || wide ? raw
        : number == TYPED_SINT ? (raw ^ sign) - sign
        : number == TYPED_UNORM ? unsigned_norm
        : number == TYPED_SNORM ? signed_norm
        : widened_half(raw);
    return uint2(value, number == TYPED_FLOAT && !wide && is_nan ? 0u : 1u);
}

// Channel bits of `bytes` (1, 2 or 4) at byte `sub` (aligned to them) of
// `dword`, by constant shifts.
uint channel_bits(uint word, uint sub, uint bytes)
{
    uint bits8 = sub == 0u ? word & 0xffu : sub == 1u ? (word >> 8u) & 0xffu
        : sub == 2u ? (word >> 16u) & 0xffu : word >> 24u;
    uint bits16 = sub == 0u ? word & 0xffffu : word >> HALF_DWORD_BITS;
    return bytes == 1u ? bits8 : bytes == 2u ? bits16 : word;
}

// How typed_at finds an element past a raw descriptor's bound.
static const uint RANGE_NOT_GIVEN = 3u;

// The typed element of `bytes` bytes at byte `offset` (a pair), of record
// `index` when `indexed`, through the descriptor at SGPR `first`: its
// address as xy, and z RANGE_IN, RANGE_OUT or RANGE_STRADDLES when
// indexed (anaconda_wave::memory::Indexed::element), RANGE_IN or
// RANGE_NOT_GIVEN past a raw bound (Buffer::bytes_at). A typed load and a
// typed store both place an element by this.
uint3 typed_at(uint first, uint bytes, bool indexed, uint index, uint2 offset)
{
    uint high = ld(first + 1u);
    uint stride = (high >> STRIDE_SHIFT) & STRIDE_BITS;
    uint records = ld(first + 2u);
    uint mode = (ld(first + 3u) & OOB_SELECT_BITS) >> OOB_SELECT_SHIFT;
    bool past_bytes = offset.y != 0u || offset.x > records || records - offset.x < bytes;
    bool out_of_range = mode == OOB_SELECT_RAW ? past_bytes
        : index >= records || (mode == OOB_SELECT_WITH_OFFSET && (offset.y != 0u || offset.x >= stride));
    // In range by OOB_SELECT 0, the offset is below the stride.
    bool straddles = mode == OOB_SELECT_RAW ? out_of_range && offset.y == 0u && offset.x < records
        : mode == OOB_SELECT_WITH_OFFSET && !out_of_range && offset.x + bytes > stride;
    uint4 raw = typed_base(first);
    uint2 element = indexed
        ? byte_address(uint2(ld(first), high & BASE_HIGH), add_pair(times_stride(index, stride), offset.x) + uint2(0u, offset.y))
        : byte_address(raw.xy, offset);
    uint range = !indexed ? (buffer_holds(raw, offset, bytes) ? RANGE_IN : RANGE_NOT_GIVEN)
        : straddles ? RANGE_STRADDLES : out_of_range ? RANGE_OUT : RANGE_IN;
    return uint3(element, range);
}

// One lane's typed load (anaconda_wave::memory, Wave64::typed_read and
// typed_element): the element of format `facts` at byte `offset` (a
// pair), of record `index` when `indexed`, through the descriptor at SGPR
// `first`, its dwords by the channel selects `selects` into `result`.
// Gives 0, or the first TYPED_ code that applies: an out-of-range element
// gives 0s, or TYPED_SELECTS_ONE when `selects_one`.
uint typed_lane(uint first, uint facts, bool indexed, uint index, uint2 offset, uint4 selects,
    bool selects_one, out uint4 result)
{
    result = uint4(0u, 0u, 0u, 0u);
    uint size = typed_channel_bytes(facts);
    uint3 placed = typed_at(first, size * typed_channels(facts), indexed, index, offset);
    if (placed.z == RANGE_STRADDLES)
    {
        return TYPED_STRADDLES;
    }
    if (placed.z == RANGE_OUT)
    {
        return selects_one ? TYPED_SELECTS_ONE : 0u;
    }
    if (placed.z == RANGE_NOT_GIVEN)
    {
        return TYPED_NOT_GIVEN;
    }
    uint2 element = placed.xy;
    if ((element.x & (size - 1u)) != 0u)
    {
        return TYPED_UNALIGNED;
    }
    uint4 channels = uint4(0u, 0u, 0u, 0u);
    uint count = typed_channels(facts);
    // Unrolled to its four channels: FXC unrolls a loop that indexes a
    // vector, and refuses one marked [loop] (X3531).
    [unroll] for (uint c = 0u; c < 4u; c++)
    {
        if (c >= count)
        {
            break;
        }
        uint2 at = add_pair(element, c * size);
        uint2 loaded = mem_dword(uint2(at.x & ~3u, at.y));
        if (loaded.y == 0u)
        {
            return TYPED_NOT_GIVEN;
        }
        uint2 made = typed_channel(channel_bits(loaded.x, at.x & 3u, size), facts);
        if (made.y == 0u)
        {
            return TYPED_HALF_NAN;
        }
        channels[c] = made.x;
    }
    uint number = (facts >> TYPED_NUMBER_SHIFT) & TYPED_FIELD_MASK;
    uint one = number == TYPED_UINT || number == TYPED_SINT ? 1u : FLOAT_ONE;
    [unroll] for (uint j = 0u; j < 4u; j++)
    {
        uint chosen = selects[j];
        result[j] = chosen == SELECT_ZERO ? 0u : chosen == SELECT_ONE ? one : channels[chosen & 3u];
    }
    return 0u;
}

// Whether a lane is active that the wave was neither launched with nor
// has as a helper (docs/shader-draw-form.md §11.2): one past the lanes
// the state holds and outside their quads (see emit.rs,
// `Emitter::instruction`).
bool outside_launched()
{
    uint2 exec = pair(EXEC);
    return (exec.x & ~(LAUNCHED_LOW | HELPERS_LOW)) != 0u
        || (exec.y & ~(LAUNCHED_HIGH | HELPERS_HIGH)) != 0u;
}

// EXEC as a lane instruction sees it: the launched lanes only.
uint2 lane_exec()
{
    return pair(EXEC) & uint2(LAUNCHED_LOW, LAUNCHED_HIGH);
}

// Whether a helper lane is active.
bool helpers_active()
{
    return nonzero(pair(EXEC) & uint2(HELPERS_LOW, HELPERS_HIGH));
}

// An export's source: each lane of `exec` the VGPR at `from`, and 0 in
// the others, into the lanes at `at`.
void export_lanes(uint at, uint from, uint2 exec)
{
    [loop] for (uint lane = 0u; lane < HELD; lane++)
    {
        st(at + lane, lane_bit(exec, lane) ? ld(from + lane) : 0u);
    }
}

// Writes the lanes of `written` their results, into the VGPR at `first`.
void write_lanes(uint first, uint2 written)
{
    [loop] for (uint lane = 0u; lane < HELD; lane++)
    {
        if (lane_bit(written, lane))
        {
            st(first + lane, lane_result[lane]);
        }
    }
}

// Dword `from / HELD` of a lane load into the VGPR at `first`, in the
// lanes of `exec`.
void write_loaded(uint first, uint from, uint2 exec)
{
    [loop] for (uint lane = 0u; lane < HELD; lane++)
    {
        if (lane_bit(exec, lane))
        {
            st(first + lane, lane_loaded[from + lane]);
        }
    }
}

void clear_received()
{
    [loop] for (uint lane = 0u; lane < HELD; lane++)
    {
        lane_received[lane] = 0u;
    }
}

// Zero bits below the lowest set bit of a value that is not zero.
uint trailing_zeros(uint value)
{
    return countbits((value & (0u - value)) - 1u);
}

// The lowest set bit's number, or -1 when there is none.
uint2 first_set(uint2 bits)
{
    if (bits.x != 0u) { return uint2(trailing_zeros(bits.x), 0u); }
    if (bits.y != 0u) { return uint2(HALF_LANES + trailing_zeros(bits.y), 0u); }
    return uint2(NOT_FOUND, 0u);
}

// Zero bits above the highest set bit of a 32-bit value, or -1 for zero.
uint2 leading_zeros_32(uint2 bits)
{
    return uint2(bits.x != 0u ? leading_zeros(bits.x) : NOT_FOUND, 0u);
}

// Zero bits above the highest set bit of a 64-bit value, or -1 for zero.
uint2 leading_zeros_64(uint2 bits)
{
    if (bits.y != 0u) { return uint2(leading_zeros(bits.y), 0u); }
    if (bits.x != 0u) { return uint2(HALF_LANES + leading_zeros(bits.x), 0u); }
    return uint2(NOT_FOUND, 0u);
}

// The first active lane, or lane 0 when none is (v_readfirstlane_b32).
uint first_lane(uint2 exec)
{
    return nonzero(exec) ? first_set(exec).x : 0u;
}

// The first lane of each quad of a dword.
static const uint QUAD_FIRSTS = 0x11111111u;
// The lanes of a dword's first quad.
static const uint QUAD_BITS = (1u << QUAD_LANES) - 1u;
// Quads in a dword.
static const uint HALF_QUADS = HALF_LANES / QUAD_LANES;

// One bit per quad of a dword, at the quad's first lane: set when any lane
// of the quad is.
uint active_quads(uint mask)
{
    uint any = mask;
    [loop] for (uint lane = 1u; lane < QUAD_LANES; lane++)
    {
        any |= mask >> lane;
    }
    return any & QUAD_FIRSTS;
}

// Every lane of each quad with an active lane.
uint2 whole_quads(uint2 mask)
{
    return uint2(active_quads(mask.x) * QUAD_BITS, active_quads(mask.y) * QUAD_BITS);
}

// One bit per quad with an active lane, the wave's first quad lowest.
uint quad_bits(uint mask)
{
    uint quads = active_quads(mask);
    uint bits = 0u;
    [loop] for (uint quad = 0u; quad < HALF_QUADS; quad++)
    {
        bits |= ((quads >> (quad * QUAD_LANES)) & 1u) << quad;
    }
    return bits;
}

uint2 quad_mask(uint2 mask)
{
    return uint2(quad_bits(mask.x) | (quad_bits(mask.y) << HALF_QUADS), 0u);
}

uint arithmetic_shift_right(uint value, uint amount)
{
    return uint(int(value) >> (amount & 31u));
}

uint2 arithmetic_shift_right_64(uint2 value, uint amount)
{
    amount &= 63u;
    if (amount == 0u) { return value; }
    if (amount < 32u)
    {
        return uint2((value.x >> amount) | (value.y << (32u - amount)),
                     arithmetic_shift_right(value.y, amount));
    }
    return uint2(arithmetic_shift_right(value.y, amount - 32u),
                 arithmetic_shift_right(value.y, 31u));
}

// A result that sets SCC when it is not zero.
uint2 flagged(uint2 result, inout bool scc)
{
    scc = nonzero(result);
    return result;
}

// A compare: no result, SCC set to `condition`.
uint2 test(bool condition, inout bool scc)
{
    scc = condition;
    return uint2(0u, 0u);
}

// Whether a 32-bit signed sum or difference overflowed, from the sign bits
// that must agree.
bool sign_bit(uint value)
{
    return (value >> 31u) != 0u;
}

// --- SOP1 ------------------------------------------------------------------

uint2 s_mov_b32(uint2 a, uint2 b, inout bool scc) { return a; }
uint2 s_mov_b64(uint2 a, uint2 b, inout bool scc) { return a; }
uint2 s_not_b32(uint2 a, uint2 b, inout bool scc) { return flagged(uint2(~a.x, 0u), scc); }
uint2 s_not_b64(uint2 a, uint2 b, inout bool scc) { return flagged(~a, scc); }

uint2 s_bcnt0_i32_b32(uint2 a, uint2 b, inout bool scc)
{
    return flagged(uint2(countbits(~a.x), 0u), scc);
}

uint2 s_bcnt0_i32_b64(uint2 a, uint2 b, inout bool scc)
{
    return flagged(uint2(countbits(~a.x) + countbits(~a.y), 0u), scc);
}

uint2 s_bcnt1_i32_b32(uint2 a, uint2 b, inout bool scc)
{
    return flagged(uint2(countbits(a.x), 0u), scc);
}

uint2 s_bcnt1_i32_b64(uint2 a, uint2 b, inout bool scc)
{
    return flagged(uint2(countbits(a.x) + countbits(a.y), 0u), scc);
}

uint2 s_ff0_i32_b32(uint2 a, uint2 b, inout bool scc) { return first_set(uint2(~a.x, 0u)); }
uint2 s_ff0_i32_b64(uint2 a, uint2 b, inout bool scc) { return first_set(~a); }
uint2 s_ff1_i32_b32(uint2 a, uint2 b, inout bool scc) { return first_set(a); }
uint2 s_ff1_i32_b64(uint2 a, uint2 b, inout bool scc) { return first_set(a); }
uint2 s_flbit_i32_b32(uint2 a, uint2 b, inout bool scc) { return leading_zeros_32(a); }
uint2 s_flbit_i32_b64(uint2 a, uint2 b, inout bool scc) { return leading_zeros_64(a); }
uint2 s_wqm_b32(uint2 a, uint2 b, inout bool scc) { return flagged(whole_quads(a), scc); }
uint2 s_wqm_b64(uint2 a, uint2 b, inout bool scc) { return flagged(whole_quads(a), scc); }
uint2 s_quadmask_b32(uint2 a, uint2 b, inout bool scc) { return flagged(quad_mask(a), scc); }
uint2 s_quadmask_b64(uint2 a, uint2 b, inout bool scc) { return flagged(quad_mask(a), scc); }
uint2 s_brev_b32(uint2 a, uint2 b, inout bool scc) { return uint2(reversebits(a.x), 0u); }

// --- SOP2 ------------------------------------------------------------------

uint2 s_add_u32(uint2 a, uint2 b, inout bool scc)
{
    uint sum = a.x + b.x;
    scc = sum < a.x;
    return uint2(sum, 0u);
}

uint2 s_sub_u32(uint2 a, uint2 b, inout bool scc)
{
    scc = b.x > a.x;
    return uint2(a.x - b.x, 0u);
}

uint2 s_addc_u32(uint2 a, uint2 b, inout bool scc)
{
    uint partial = a.x + b.x;
    uint sum = partial + (scc ? 1u : 0u);
    scc = partial < a.x || sum < partial;
    return uint2(sum, 0u);
}

uint2 s_subb_u32(uint2 a, uint2 b, inout bool scc)
{
    uint borrow = scc ? 1u : 0u;
    scc = b.x > a.x || (b.x == a.x && borrow != 0u);
    return uint2(a.x - b.x - borrow, 0u);
}

uint2 s_add_i32(uint2 a, uint2 b, inout bool scc)
{
    uint sum = a.x + b.x;
    scc = sign_bit(~(a.x ^ b.x) & (a.x ^ sum));
    return uint2(sum, 0u);
}

uint2 s_sub_i32(uint2 a, uint2 b, inout bool scc)
{
    uint difference = a.x - b.x;
    scc = sign_bit((a.x ^ b.x) & (a.x ^ difference));
    return uint2(difference, 0u);
}

uint2 s_mul_i32(uint2 a, uint2 b, inout bool scc) { return uint2(a.x * b.x, 0u); }
uint2 s_mul_hi_u32(uint2 a, uint2 b, inout bool scc) { return uint2(v_mul_hi_u32(a.x, b.x), 0u); }

// The signed product's high dword is the unsigned one's less each source
// that the other's sign bit made 2^32 too large.
uint2 s_mul_hi_i32(uint2 a, uint2 b, inout bool scc)
{
    uint high = v_mul_hi_u32(a.x, b.x);
    high -= sign_bit(a.x) ? b.x : 0u;
    high -= sign_bit(b.x) ? a.x : 0u;
    return uint2(high, 0u);
}

// A minimum or maximum: source 0 when `first`, else source 1, and SCC set
// when source 0 is the one chosen; on equal sources a minimum chooses
// source 1 and a maximum source 0.
uint2 chosen(bool first, uint2 a, uint2 b, inout bool scc)
{
    scc = first;
    return uint2(first ? a.x : b.x, 0u);
}

uint2 s_min_u32(uint2 a, uint2 b, inout bool scc) { return chosen(a.x < b.x, a, b, scc); }
uint2 s_max_u32(uint2 a, uint2 b, inout bool scc) { return chosen(a.x >= b.x, a, b, scc); }
uint2 s_min_i32(uint2 a, uint2 b, inout bool scc) { return chosen(int(a.x) < int(b.x), a, b, scc); }
uint2 s_max_i32(uint2 a, uint2 b, inout bool scc) { return chosen(int(a.x) >= int(b.x), a, b, scc); }
uint2 s_and_b32(uint2 a, uint2 b, inout bool scc) { return flagged(a & b, scc); }
uint2 s_and_b64(uint2 a, uint2 b, inout bool scc) { return flagged(a & b, scc); }
uint2 s_or_b32(uint2 a, uint2 b, inout bool scc) { return flagged(a | b, scc); }
uint2 s_or_b64(uint2 a, uint2 b, inout bool scc) { return flagged(a | b, scc); }
uint2 s_xor_b32(uint2 a, uint2 b, inout bool scc) { return flagged(a ^ b, scc); }
uint2 s_xor_b64(uint2 a, uint2 b, inout bool scc) { return flagged(a ^ b, scc); }
uint2 s_andn2_b32(uint2 a, uint2 b, inout bool scc) { return flagged(uint2(a.x & ~b.x, 0u), scc); }
uint2 s_andn2_b64(uint2 a, uint2 b, inout bool scc) { return flagged(a & ~b, scc); }
uint2 s_orn2_b32(uint2 a, uint2 b, inout bool scc) { return flagged(uint2(a.x | ~b.x, 0u), scc); }
uint2 s_orn2_b64(uint2 a, uint2 b, inout bool scc) { return flagged(a | ~b, scc); }
uint2 s_nand_b32(uint2 a, uint2 b, inout bool scc) { return flagged(uint2(~(a.x & b.x), 0u), scc); }
uint2 s_nand_b64(uint2 a, uint2 b, inout bool scc) { return flagged(~(a & b), scc); }
uint2 s_nor_b32(uint2 a, uint2 b, inout bool scc) { return flagged(uint2(~(a.x | b.x), 0u), scc); }
uint2 s_nor_b64(uint2 a, uint2 b, inout bool scc) { return flagged(~(a | b), scc); }
uint2 s_xnor_b32(uint2 a, uint2 b, inout bool scc) { return flagged(uint2(~(a.x ^ b.x), 0u), scc); }
uint2 s_xnor_b64(uint2 a, uint2 b, inout bool scc) { return flagged(~(a ^ b), scc); }

// 32-bit shifts read the low 5 bits of the amount, as the hardware does.
uint2 s_lshl_b32(uint2 a, uint2 b, inout bool scc)
{
    return flagged(uint2(a.x << (b.x & 31u), 0u), scc);
}

uint2 s_lshl_b64(uint2 a, uint2 b, inout bool scc)
{
    return flagged(shift_left_64(a, b.x), scc);
}

uint2 s_lshr_b32(uint2 a, uint2 b, inout bool scc)
{
    return flagged(uint2(a.x >> (b.x & 31u), 0u), scc);
}

uint2 s_lshr_b64(uint2 a, uint2 b, inout bool scc)
{
    return flagged(shift_right_64(a, b.x), scc);
}

uint2 s_ashr_i32(uint2 a, uint2 b, inout bool scc)
{
    return flagged(uint2(arithmetic_shift_right(a.x, b.x), 0u), scc);
}

uint2 s_ashr_i64(uint2 a, uint2 b, inout bool scc)
{
    return flagged(arithmetic_shift_right_64(a, b.x), scc);
}

// The width of the field `s_bfe_u32`'s second source names: its bits 22:16.
uint field_width(uint field)
{
    return (field >> FIELD_WIDTH_SHIFT) & FIELD_WIDTH_BITS;
}

// The field of `a` that `b` names, from the bit `b`'s FIELD_OFFSET bits
// give, and SCC set when it is not zero. The caller refuses a width of 32
// or more, which has no established mask.
uint2 s_bfe_u32(uint2 a, uint2 b, out bool scc)
{
    uint mask = (1u << (field_width(b.x) & 31u)) - 1u;
    uint2 result = uint2((a.x >> (b.x & FIELD_OFFSET)) & mask, 0u);
    scc = nonzero(result);
    return result;
}

// The same field with its top bit copied above it; a width of 0 gives 0.
// The caller also refuses a field that runs past bit 31, so the field's
// top bit is at or below bit 31 and both shifts are below 32.
uint2 s_bfe_i32(uint2 a, uint2 b, out bool scc)
{
    uint width = field_width(b.x) & 31u;
    uint offset = b.x & FIELD_OFFSET;
    uint top = a.x << ((32u - offset - width) & 31u);
    uint2 result = uint2(width == 0u ? 0u : arithmetic_shift_right(top, 32u - width), 0u);
    scc = nonzero(result);
    return result;
}

uint2 s_cselect_b32(uint2 a, uint2 b, inout bool scc) { return scc ? a : b; }
uint2 s_cselect_b64(uint2 a, uint2 b, inout bool scc) { return scc ? a : b; }

// --- SOPC ------------------------------------------------------------------

uint2 s_cmp_eq_i32(uint2 a, uint2 b, inout bool scc) { return test(a.x == b.x, scc); }
uint2 s_cmp_lg_i32(uint2 a, uint2 b, inout bool scc) { return test(a.x != b.x, scc); }
uint2 s_cmp_gt_i32(uint2 a, uint2 b, inout bool scc) { return test(int(a.x) > int(b.x), scc); }
uint2 s_cmp_ge_i32(uint2 a, uint2 b, inout bool scc) { return test(int(a.x) >= int(b.x), scc); }
uint2 s_cmp_lt_i32(uint2 a, uint2 b, inout bool scc) { return test(int(a.x) < int(b.x), scc); }
uint2 s_cmp_le_i32(uint2 a, uint2 b, inout bool scc) { return test(int(a.x) <= int(b.x), scc); }
uint2 s_cmp_eq_u32(uint2 a, uint2 b, inout bool scc) { return test(a.x == b.x, scc); }
uint2 s_cmp_lg_u32(uint2 a, uint2 b, inout bool scc) { return test(a.x != b.x, scc); }
uint2 s_cmp_gt_u32(uint2 a, uint2 b, inout bool scc) { return test(a.x > b.x, scc); }
uint2 s_cmp_ge_u32(uint2 a, uint2 b, inout bool scc) { return test(a.x >= b.x, scc); }
uint2 s_cmp_lt_u32(uint2 a, uint2 b, inout bool scc) { return test(a.x < b.x, scc); }
uint2 s_cmp_le_u32(uint2 a, uint2 b, inout bool scc) { return test(a.x <= b.x, scc); }

uint2 s_cmp_eq_u64(uint2 a, uint2 b, inout bool scc)
{
    return test(a.x == b.x && a.y == b.y, scc);
}

uint2 s_cmp_lg_u64(uint2 a, uint2 b, inout bool scc)
{
    return test(a.x != b.x || a.y != b.y, scc);
}

uint2 s_bitcmp0_b32(uint2 a, uint2 b, inout bool scc)
{
    return test(!lane_bit(uint2(a.x, 0u), b.x & 31u), scc);
}

uint2 s_bitcmp1_b32(uint2 a, uint2 b, inout bool scc)
{
    return test(lane_bit(uint2(a.x, 0u), b.x & 31u), scc);
}

uint2 s_bitcmp0_b64(uint2 a, uint2 b, inout bool scc)
{
    return test(!lane_bit(a, b.x & 63u), scc);
}

uint2 s_bitcmp1_b64(uint2 a, uint2 b, inout bool scc)
{
    return test(lane_bit(a, b.x & 63u), scc);
}

// --- EXEC operations: the new EXEC from source 0 and EXEC ------------------

uint2 s_and_saveexec_b64(uint2 s, uint2 e) { return s & e; }
uint2 s_or_saveexec_b64(uint2 s, uint2 e) { return s | e; }
uint2 s_xor_saveexec_b64(uint2 s, uint2 e) { return s ^ e; }
uint2 s_andn2_saveexec_b64(uint2 s, uint2 e) { return s & ~e; }
uint2 s_orn2_saveexec_b64(uint2 s, uint2 e) { return s | ~e; }
uint2 s_nand_saveexec_b64(uint2 s, uint2 e) { return ~(s & e); }
uint2 s_nor_saveexec_b64(uint2 s, uint2 e) { return ~(s | e); }
uint2 s_xnor_saveexec_b64(uint2 s, uint2 e) { return ~(s ^ e); }
uint2 s_andn1_saveexec_b64(uint2 s, uint2 e) { return ~s & e; }
uint2 s_orn1_saveexec_b64(uint2 s, uint2 e) { return ~s | e; }
uint2 s_andn1_wrexec_b64(uint2 s, uint2 e) { return ~s & e; }
uint2 s_andn2_wrexec_b64(uint2 s, uint2 e) { return s & ~e; }

// --- The vector ALU, one lane: D from source 0 and source 1 -----------------

uint v_mov_b32(uint a, uint b) { return a; }
uint v_not_b32(uint a, uint b) { return ~a; }
uint v_bfrev_b32(uint a, uint b) { return reversebits(a); }
uint v_add_nc_u32(uint a, uint b) { return a + b; }
uint v_mul_lo_u32(uint a, uint b) { return a * b; }
uint v_sub_nc_u32(uint a, uint b) { return a - b; }
uint v_subrev_nc_u32(uint a, uint b) { return b - a; }
uint v_and_b32(uint a, uint b) { return a & b; }
uint v_or_b32(uint a, uint b) { return a | b; }
uint v_xor_b32(uint a, uint b) { return a ^ b; }
uint v_xnor_b32(uint a, uint b) { return ~(a ^ b); }
uint v_lshlrev_b32(uint a, uint b) { return b << (a & 31u); }
uint v_lshrrev_b32(uint a, uint b) { return b >> (a & 31u); }
uint v_ashrrev_i32(uint a, uint b) { return arithmetic_shift_right(b, a); }
// The count of the shift is its low 5 bits, as the other shifts'.
uint v_lshl_add_u32(uint a, uint b, uint c) { return (a << (b & 31u)) + c; }
uint v_lshl_or_b32(uint a, uint b, uint c) { return (a << (b & 31u)) | c; }
uint v_add_lshl_u32(uint a, uint b, uint c) { return (a + b) << (c & 31u); }
uint v_xad_u32(uint a, uint b, uint c) { return (a ^ b) + c; }
uint v_or3_b32(uint a, uint b, uint c) { return a | b | c; }
uint v_and_or_b32(uint a, uint b, uint c) { return (a & b) | c; }
uint v_add3_u32(uint a, uint b, uint c) { return a + b + c; }
uint v_min_u32(uint a, uint b) { return min(a, b); }
uint v_max_u32(uint a, uint b) { return max(a, b); }
uint v_min_i32(uint a, uint b) { return uint(min(int(a), int(b))); }
uint v_max_i32(uint a, uint b) { return uint(max(int(a), int(b))); }
uint v_min3_u32(uint a, uint b, uint c) { return min(min(a, b), c); }
uint v_max3_u32(uint a, uint b, uint c) { return max(max(a, b), c); }
uint v_min3_i32(uint a, uint b, uint c) { return uint(min(min(int(a), int(b)), int(c))); }
uint v_max3_i32(uint a, uint b, uint c) { return uint(max(max(int(a), int(b)), int(c))); }

// The bits a 24-bit multiply reads of its first two sources: 23:0.
static const uint MULTIPLY_24_BITS = 24u;

// The low 32 bits of the product of the sources' low 24 bits, as
// unsigned or as signed numbers, plus source 2 (none for v_mul_u32_u24).
uint v_mad_u32_u24(uint a, uint b, uint c)
{
    uint low = (1u << MULTIPLY_24_BITS) - 1u;
    return (a & low) * (b & low) + c;
}

uint v_mul_u32_u24(uint a, uint b)
{
    return v_mad_u32_u24(a, b, 0u);
}

uint v_mad_i32_i24(uint a, uint b, uint c)
{
    uint unused = 32u - MULTIPLY_24_BITS;
    return uint((int(a << unused) >> unused) * (int(b << unused) >> unused)) + c;
}

// The `c[4:0]` bits of `a` from bit `b[4:0]`: a width of 0 gives 0, and
// bits past bit 31 are 0, or copies of bit 31 for the signed field, whose
// top bit is copied above it.
uint v_bfe_u32(uint a, uint b, uint c)
{
    return (a >> (b & 31u)) & ((1u << (c & 31u)) - 1u);
}

uint v_bfe_i32(uint a, uint b, uint c)
{
    uint width = c & 31u;
    int shifted = int(a) >> (b & 31u);
    // A width of 0 shifts by 0 and is masked to 0 instead.
    uint above = (32u - width) & 31u;
    return width == 0u ? 0u : uint((shifted << above) >> above);
}

// A `v_perm_b32` selector byte that gives 0, the first that gives 0xff (as
// all above it do), and the first of the four that give copies of bit 7 of
// byte 1, 3, 5 or 7.
static const uint PERM_ZERO = 0x0cu;
static const uint PERM_ONES = 0x0du;
static const uint PERM_SIGNS = 8u;

// The byte of `b` (bytes 0 to 3) and `a` (bytes 4 to 7) that `selector`
// names, a copy of the sign of an odd one, or a constant.
uint permuted_byte(uint a, uint b, uint selector)
{
    // Every case is computed and one chosen, and the sign bits are named by
    // fixed masks, with no shift by a computed count: the if/else chain,
    // and then the same cases with a shift by (odd & 3) * 8 + 7, each gave
    // some lanes the sign of the wrong byte on WARP.
    uint plain = ((selector < 4u ? b : a) >> ((selector & 3u) * 8u)) & 0xffu;
    // Selectors 8 to 11: bit 1 picks the source, bit 0 the byte (1 or 3).
    uint signs = (selector & 2u) != 0u ? a : b;
    uint sign_bit = (selector & 1u) != 0u ? 0x80000000u : 0x8000u;
    uint sign = (signs & sign_bit) != 0u ? 0xffu : 0u;
    uint low = selector >= PERM_SIGNS ? sign : plain;
    uint constant = selector == PERM_ZERO ? 0u : low;
    return selector >= PERM_ONES ? 0xffu : constant;
}

uint v_perm_b32(uint a, uint b, uint c)
{
    uint d = 0u;
    [unroll] for (uint place = 0u; place < 4u; place++)
    {
        d |= permuted_byte(a, b, (c >> (place * 8u)) & 0xffu) << (place * 8u);
    }
    return d;
}

// The bits above the highest set bit, below the lowest set bit, and from
// bit 31 down to the highest bit unlike bit 31; -1 when there is none.
uint v_ffbh_u32(uint a, uint b) { return a != 0u ? leading_zeros(a) : NOT_FOUND; }
uint v_ffbl_b32(uint a, uint b) { return a != 0u ? trailing_zeros(a) : NOT_FOUND; }
uint v_ffbh_i32(uint a, uint b)
{
    uint unlike = a ^ uint(int(a) >> 31u);
    return unlike != 0u ? leading_zeros(unlike) : NOT_FOUND;
}

// The set bits of source 0, plus source 1.
uint v_bcnt_u32_b32(uint a, uint b) { return countbits(a) + b; }

// The lanes of `mask`'s low or high dword that are below wave lane `lane`,
// counted, plus source 1.
uint v_mbcnt_lo_u32_b32(uint lane, uint a, uint b)
{
    uint below = lane < HALF_LANES ? (1u << (lane & 31u)) - 1u : 0xffffffffu;
    return countbits(a & below) + b;
}

uint v_mbcnt_hi_u32_b32(uint lane, uint a, uint b)
{
    uint below = lane > HALF_LANES ? (1u << (lane & 31u)) - 1u : 0u;
    return countbits(a & below) + b;
}

// The half float nearest single float `bits` on the side of zero: a
// finite value past the largest half float gives the largest, a value
// below 2^-14 a half denormal, a NaN a quiet half NaN with its sign and
// the top of its payload (anaconda_wave::vector::half_toward_zero, where
// the two inferred cases are said).
uint half_toward_zero(uint bits)
{
    uint sign = (bits >> 16u) & 0x8000u;
    uint exponent = (bits >> 23u) & 0xffu;
    uint fraction = bits & 0x7fffffu;
    uint normal = ((exponent - 112u) << 10u) | (fraction >> 13u);
    // In units of 2^-24; a shift of 32 or more leaves nothing.
    uint shift = 126u - exponent;
    uint denormal = shift < 32u ? (0x800000u | fraction) >> shift : 0u;
    uint magnitude = exponent == 0xffu ? (fraction != 0u ? 0x7e00u | (fraction >> 13u) : 0x7c00u)
        : exponent >= 143u ? 0x7bffu
        : exponent > 112u ? normal
        : exponent != 0u ? denormal
        : 0u;
    return sign | magnitude;
}

uint v_cvt_pkrtz_f16_f32(uint a, uint b)
{
    return half_toward_zero(a) | (half_toward_zero(b) << 16u);
}

uint v_add_co_u32(uint a, uint b, out bool carry)
{
    uint sum = a + b;
    carry = sum < a;
    return sum;
}

uint v_sub_co_u32(uint a, uint b, out bool carry)
{
    carry = b > a;
    return a - b;
}

uint v_subrev_co_u32(uint a, uint b, out bool carry)
{
    carry = a > b;
    return b - a;
}

uint v_add_co_ci_u32(uint a, uint b, bool carry_in, out bool carry)
{
    uint partial = a + b;
    uint sum = partial + (carry_in ? 1u : 0u);
    carry = partial < a || sum < partial;
    return sum;
}

uint v_sub_co_ci_u32(uint a, uint b, bool borrow_in, out bool carry)
{
    carry = b > a || (b == a && borrow_in);
    return a - b - (borrow_in ? 1u : 0u);
}

uint v_subrev_co_ci_u32(uint a, uint b, bool borrow_in, out bool carry)
{
    return v_sub_co_ci_u32(b, a, borrow_in, carry);
}

// --- The 32-bit integer compares, one lane ---------------------------------

bool cmp_f_i32(uint a, uint b) { return false; }
bool cmp_lt_i32(uint a, uint b) { return int(a) < int(b); }
bool cmp_eq_i32(uint a, uint b) { return a == b; }
bool cmp_le_i32(uint a, uint b) { return int(a) <= int(b); }
bool cmp_gt_i32(uint a, uint b) { return int(a) > int(b); }
bool cmp_ne_i32(uint a, uint b) { return a != b; }
bool cmp_ge_i32(uint a, uint b) { return int(a) >= int(b); }
bool cmp_t_i32(uint a, uint b) { return true; }
bool cmp_f_u32(uint a, uint b) { return false; }
bool cmp_lt_u32(uint a, uint b) { return a < b; }
bool cmp_eq_u32(uint a, uint b) { return a == b; }
bool cmp_le_u32(uint a, uint b) { return a <= b; }
bool cmp_gt_u32(uint a, uint b) { return a > b; }
bool cmp_ne_u32(uint a, uint b) { return a != b; }
bool cmp_ge_u32(uint a, uint b) { return a >= b; }
bool cmp_t_u32(uint a, uint b) { return true; }
