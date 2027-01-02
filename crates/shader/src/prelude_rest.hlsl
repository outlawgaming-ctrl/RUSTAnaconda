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

// mem_dword's of an address `within` its buffer's bounds, else 0 and 0. One
// past them is not looked for: no region need hold it, and an entry that
// learns would report it as an address to learn.
uint2 mem_dword_in(uint2 address, bool within)
{
    uint2 dword = uint2(0u, 0u);
    if (within)
    {
        dword = mem_dword(address);
    }
    return dword;
}

// The dword at byte `at` (a pair) of buffer `buffer` (buffer_shape's
// form), with y 1 when it lies wholly within the bound and the memory
// gives it, else 0 and 0.
uint2 buffer_dword(uint4 buffer, uint2 at)
{
    return mem_dword_in(byte_address(buffer.xy, at), buffer_holds(buffer, at, DWORD_BYTES));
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

// What lane_dword's y gives for an out-of-range dword it does not read
// as 0: its channel select is 1, or (OOB_SELECT 3) it straddles
// num_records bytes.
static const uint LOADED_SELECTS_ONE = 2u;
static const uint LOADED_STRADDLES = 3u;

// How indexed_at, lane_at and typed_at find a dword or an element: in
// range, out of range, or (OOB_SELECT 3) out of range and straddling
// num_records bytes; or past a raw descriptor's bound, where nothing is
// given.
static const uint RANGE_IN = 0u;
static const uint RANGE_OUT = 1u;
static const uint RANGE_STRADDLES = 2u;
static const uint RANGE_NOT_GIVEN = 3u;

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

// The dword a lane access names, at byte `at` (a pair): of the raw buffer
// `base` (descriptor_base's form), or where that is none (z 0) of record
// `index` of the buffer at SGPR `first`. Its address as xy, and z a RANGE_
// constant. So the two kinds of descriptor share one look at the memory.
uint3 lane_at(uint4 base, uint first, uint index, uint2 at)
{
    uint3 placed;
    if (base.z != 0u)
    {
        bool holds = buffer_holds(base, at, DWORD_BYTES);
        placed = uint3(byte_address(base.xy, at), holds ? RANGE_IN : RANGE_NOT_GIVEN);
    }
    else
    {
        placed = indexed_at(first, index, at);
    }
    return placed;
}

// Dword `i` of a lane load, where lane_at puts it: y 1 when it is read, 0
// when the memory does not give it, LOADED_STRADDLES or LOADED_SELECTS_ONE
// when it is out of a record's range and refused; such a dword otherwise
// reads 0 (anaconda_wave::memory::Indexed).
uint2 lane_dword(uint4 base, uint first, uint index, uint2 at, uint i)
{
    uint3 placed = lane_at(base, first, index, at);
    uint2 loaded = mem_dword_in(placed.xy, placed.z == RANGE_IN);
    bool one = ((ld(first + 3u) >> (i * SELECT_BITS)) & SELECT_MASK) == SELECT_ONE;
    uint refused_y = placed.z == RANGE_STRADDLES ? LOADED_STRADDLES : one ? LOADED_SELECTS_ONE : 1u;
    return placed.z == RANGE_IN || placed.z == RANGE_NOT_GIVEN ? loaded : uint2(0u, refused_y);
}

// Where a lane's write puts the dword lane_at finds: mem_place's when in
// range, else y PLACE_NOT_GIVEN (past a raw bound), PLACE_DROPPED (not
// written) or PLACE_STRADDLES (refused).
uint2 lane_place(uint4 base, uint first, uint index, uint2 at)
{
    uint3 placed = lane_at(base, first, index, at);
    uint2 place = mem_place(placed.xy);
    uint outside = placed.z == RANGE_NOT_GIVEN ? PLACE_NOT_GIVEN
        : placed.z == RANGE_STRADDLES ? PLACE_STRADDLES : PLACE_DROPPED;
    return placed.z == RANGE_IN ? place : uint2(0u, outside);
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

uint2 s_abs_i32(uint2 a, uint2 b, inout bool scc)
{
    return flagged(uint2(sign_bit(a.x) ? 0u - a.x : a.x, 0u), scc);
}
uint2 s_brev_b32(uint2 a, uint2 b, inout bool scc) { return uint2(reversebits(a.x), 0u); }

// --- SOP2 ------------------------------------------------------------------

// As many ones as `a[4:0]` says, from bit `b[4:0]`.
uint v_bfm_b32(uint a, uint b) { return ((1u << (a & 31u)) - 1u) << (b & 31u); }
uint2 s_bfm_b32(uint2 a, uint2 b, inout bool scc) { return uint2(v_bfm_b32(a.x, b.x), 0u); }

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
uint v_mul_hi_i32(uint a, uint b)
{
    uint high = v_mul_hi_u32(a, b);
    high -= sign_bit(a) ? b : 0u;
    return high - (sign_bit(b) ? a : 0u);
}

uint2 s_mul_hi_i32(uint2 a, uint2 b, inout bool scc) { return uint2(v_mul_hi_i32(a.x, b.x), 0u); }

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
uint v_bfi_b32(uint a, uint b, uint c) { return (a & b) | (~a & c); }
uint v_add3_u32(uint a, uint b, uint c) { return a + b + c; }
uint v_min_u32(uint a, uint b) { return min(a, b); }
uint v_max_u32(uint a, uint b) { return max(a, b); }
uint v_min_i32(uint a, uint b) { return uint(min(int(a), int(b))); }
uint v_max_i32(uint a, uint b) { return uint(max(int(a), int(b))); }
uint v_min3_u32(uint a, uint b, uint c) { return min(min(a, b), c); }
uint v_max3_u32(uint a, uint b, uint c) { return max(max(a, b), c); }
uint v_min3_i32(uint a, uint b, uint c) { return uint(min(min(int(a), int(b)), int(c))); }
uint v_max3_i32(uint a, uint b, uint c) { return uint(max(max(int(a), int(b)), int(c))); }
uint v_med3_u32(uint a, uint b, uint c) { return max(min(a, b), min(max(a, b), c)); }
uint v_med3_i32(uint a, uint b, uint c)
{
    return uint(max(min(int(a), int(b)), min(max(int(a), int(b)), int(c))));
}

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

int low_24_signed(uint a)
{
    uint unused = 32u - MULTIPLY_24_BITS;
    return int(a << unused) >> unused;
}

uint v_mul_i32_i24(uint a, uint b) { return uint(low_24_signed(a) * low_24_signed(b)); }
uint v_mad_i32_i24(uint a, uint b, uint c) { return v_mul_i32_i24(a, b) + c; }
uint v_mul_hi_i32_i24(uint a, uint b)
{
    return v_mul_hi_i32(uint(low_24_signed(a)), uint(low_24_signed(b)));
}

// The low dword of `a` and `b`, `a` the high one, shifted right.
uint v_alignbit_b32(uint a, uint b, uint c) { return shift_right_64(uint2(b, a), c & 31u).x; }
// The same by `c` bytes, 0 to 3.
uint v_alignbyte_b32(uint a, uint b, uint c) { return v_alignbit_b32(a, b, c * 8u); }

// The sum and the 16-bit shifts of low words: the caller keeps the low word
// of each.
uint v_add_nc_u16(uint a, uint b) { return a + b; }
static const uint WORD_SHIFT = 15u;
uint v_lshlrev_b16(uint a, uint b) { return b << (a & WORD_SHIFT); }
uint v_lshrrev_b16(uint a, uint b) { return b >> (a & WORD_SHIFT); }
uint v_ashrrev_i16(uint a, uint b) { return uint(int(b << 16u) >> (16u + (a & WORD_SHIFT))); }

// The same of each word, by a count in the other source's. A left shift of the
// high word alone leaves its low bits clear.
uint v_pk_lshlrev_b16(uint a, uint b)
{
    return (v_lshlrev_b16(a, b) & 0xffffu) | v_lshlrev_b16(a >> 16u, b & 0xffff0000u);
}
uint v_pk_lshrrev_b16(uint a, uint b)
{
    return v_lshrrev_b16(a, b & 0xffffu) | (v_lshrrev_b16(a >> 16u, b) & 0xffff0000u);
}

// The shifts of two dwords, by a count of bits 5:0.
uint2 v_lshlrev_b64(uint a, uint2 b) { return shift_left_64(b, a); }
uint2 v_lshrrev_b64(uint a, uint2 b) { return shift_right_64(b, a); }
uint2 v_ashrrev_i64(uint a, uint2 b) { return arithmetic_shift_right_64(b, a); }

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

// Its four bytes are written out: DXC goes over the whole entry again for
// each loop it unrolls.
uint v_perm_b32(uint a, uint b, uint c)
{
    uint low = permuted_byte(a, b, c & 0xffu) | permuted_byte(a, b, (c >> 8u) & 0xffu) << 8u;
    uint high = permuted_byte(a, b, (c >> 16u) & 0xffu) | permuted_byte(a, b, c >> 24u) << 8u;
    return low | high << 16u;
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

uint v_cvt_pkrtz_f16_f32(uint a, uint b)
{
    return half_rounded(a, true) | (half_rounded(b, true) << 16u);
}

// The words the instruction names are read before (sdwa::SubDword::of).
uint v_pack_b32_f16(uint a, uint b) { return a | (b << 16u); }

// The half-float round mode is given: it is the wave's (HALF_TOWARD_ZERO).
uint v_cvt_f16_f32(uint a, bool toward_zero) { return half_rounded(a, toward_zero); }
uint v_cvt_f32_f16(uint a) { return widened_half(a); }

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

// --- The integer compares, one lane -----------------------------------------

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

// Of the low 16 bits of each source.
bool cmp_lt_i16(uint a, uint b) { return int(a << 16u) < int(b << 16u); }
bool cmp_eq_i16(uint a, uint b) { return int(a << 16u) == int(b << 16u); }
bool cmp_le_i16(uint a, uint b) { return int(a << 16u) <= int(b << 16u); }
bool cmp_gt_i16(uint a, uint b) { return int(a << 16u) > int(b << 16u); }
bool cmp_ne_i16(uint a, uint b) { return int(a << 16u) != int(b << 16u); }
bool cmp_ge_i16(uint a, uint b) { return int(a << 16u) >= int(b << 16u); }
bool cmp_lt_u16(uint a, uint b) { return (a & 0xffffu) < (b & 0xffffu); }
bool cmp_eq_u16(uint a, uint b) { return (a & 0xffffu) == (b & 0xffffu); }
bool cmp_le_u16(uint a, uint b) { return (a & 0xffffu) <= (b & 0xffffu); }
bool cmp_gt_u16(uint a, uint b) { return (a & 0xffffu) > (b & 0xffffu); }
bool cmp_ne_u16(uint a, uint b) { return (a & 0xffffu) != (b & 0xffffu); }
bool cmp_ge_u16(uint a, uint b) { return (a & 0xffffu) >= (b & 0xffffu); }

// Of two dwords each, the low one in x.
bool cmp_eq_u64(uint2 a, uint2 b) { return a.x == b.x && a.y == b.y; }
bool cmp_lt_u64(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
bool cmp_f_u64(uint2 a, uint2 b) { return false; }
bool cmp_le_u64(uint2 a, uint2 b) { return !cmp_lt_u64(b, a); }
bool cmp_gt_u64(uint2 a, uint2 b) { return cmp_lt_u64(b, a); }
bool cmp_ne_u64(uint2 a, uint2 b) { return !cmp_eq_u64(a, b); }
bool cmp_ge_u64(uint2 a, uint2 b) { return !cmp_lt_u64(a, b); }
bool cmp_t_u64(uint2 a, uint2 b) { return true; }

// Signed: the sign bit flipped puts them in the unsigned order.
uint2 unsigned_order(uint2 a) { return uint2(a.x, a.y ^ 0x80000000u); }
bool cmp_f_i64(uint2 a, uint2 b) { return cmp_f_u64(unsigned_order(a), unsigned_order(b)); }
bool cmp_lt_i64(uint2 a, uint2 b) { return cmp_lt_u64(unsigned_order(a), unsigned_order(b)); }
bool cmp_eq_i64(uint2 a, uint2 b) { return cmp_eq_u64(unsigned_order(a), unsigned_order(b)); }
bool cmp_le_i64(uint2 a, uint2 b) { return cmp_le_u64(unsigned_order(a), unsigned_order(b)); }
bool cmp_gt_i64(uint2 a, uint2 b) { return cmp_gt_u64(unsigned_order(a), unsigned_order(b)); }
bool cmp_ne_i64(uint2 a, uint2 b) { return cmp_ne_u64(unsigned_order(a), unsigned_order(b)); }
bool cmp_ge_i64(uint2 a, uint2 b) { return cmp_ge_u64(unsigned_order(a), unsigned_order(b)); }
bool cmp_t_i64(uint2 a, uint2 b) { return cmp_t_u64(unsigned_order(a), unsigned_order(b)); }
