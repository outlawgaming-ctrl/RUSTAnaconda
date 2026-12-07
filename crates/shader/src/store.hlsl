
// A typed store's helpers (anaconda_wave::store, Wave64::typed_targets
// and typed_write), added after the prelude to a program lowered with
// writable memory the first time one of its instructions is a typed
// store. They write through memory_merge (compute.rs, written_memory).

// 2 to the power a subnormal half float's fraction counts below 1.
static const float HALF_SUBNORMAL_UNITS = 16777216.0;
// A single float's exponent field.
static const uint SINGLE_EXPONENT = 0xffu;

// The half float whose bits widened_half makes single float `value`, when
// one does: the fraction cut to a half's, a magnitude past the largest
// half an infinity, and one below the smallest normal half the subnormal
// its magnitude times 2^24 cuts to (anaconda_wave::memory's
// `half_candidate`). Shifts by constants only.
uint half_candidate(uint value)
{
    uint sign = (value >> HALF_DWORD_BITS) & HALF_SIGN;
    uint exponent = (value >> FLOAT_FRACTION_BITS) & SINGLE_EXPONENT;
    uint field = exponent > HALF_TO_FLOAT_BIAS ? exponent - HALF_TO_FLOAT_BIAS : 0u;
    uint subnormal = (uint)(abs(asfloat(value)) * HALF_SUBNORMAL_UNITS);
    uint normal = (field << HALF_FRACTION_BITS)
        | ((value & FLOAT_FRACTION) >> (FLOAT_FRACTION_BITS - HALF_FRACTION_BITS));
    return sign | (field == 0u ? subnormal : field >= HALF_EXPONENT ? HALF_EXPONENT << HALF_FRACTION_BITS : normal);
}

// The channel bits typed format `facts` stores for dword `value`, with y
// 1, or y 0 when no bits' typed_channel gives `value` back
// (anaconda_wave::memory::Typed::stored). The candidate is the nearest
// bits; an exact value's nearest is the same in single and double floats.
uint2 typed_stored(uint value, uint facts)
{
    uint size_log = facts & TYPED_SIZE_LOG;
    uint number = (facts >> TYPED_NUMBER_SHIFT) & TYPED_FIELD_MASK;
    uint mask = size_log == 0u ? 0xffu : size_log == 1u ? 0xffffu : 0xffffffffu;
    float f = asfloat(value);
    float unsigned_max = float(mask);
    float signed_max = float(mask >> 1u);
    uint as_unorm = (uint)clamp(round(f * unsigned_max), 0.0, unsigned_max) & mask;
    uint as_snorm = asuint((int)clamp(round(f * signed_max), -signed_max, signed_max)) & mask;
    uint candidate = size_log == 2u ? value
        : number == TYPED_UINT || number == TYPED_SINT ? value & mask
        : number == TYPED_UNORM ? as_unorm
        : number == TYPED_SNORM ? as_snorm
        : half_candidate(value);
    uint2 made = typed_channel(candidate, facts);
    return uint2(candidate, made.y == 1u && made.x == value ? 1u : 0u);
}

// `bits` moved to byte `sub` of a dword, by constant shifts.
uint channel_placed(uint bits, uint sub)
{
    return sub == 0u ? bits : sub == 1u ? bits << 8u : sub == 2u ? bits << 16u : bits << 24u;
}

// One lane's typed store: the element of format `facts` at byte `offset`
// (a pair) with the SGPR offset `soffset` added, of record `index` when
// `indexed`, through the descriptor at SGPR `first`, its channels made
// from `data`. Gives 0, or the first TYPED_ code that applies: an
// out-of-range element gives 0 and is not written. With `writing`, writes
// each channel's bytes, keeping the rest of its dword; run first without,
// for every lane, so a refused store writes nothing.
uint typed_store(uint first, uint facts, bool indexed, uint index, uint2 offset, uint soffset,
    uint4 data, bool writing)
{
    uint size = typed_channel_bytes(facts);
    uint count = typed_channels(facts);
    uint3 counted = typed_at(first, size * count, indexed, index, add_pair(offset, soffset));
    uint3 uncounted = typed_at(first, size * count, indexed, index, offset);
    if (counted.z != uncounted.z)
    {
        return TYPED_SOFFSET;
    }
    if (counted.z == RANGE_OUT)
    {
        return 0u;
    }
    if (counted.z == RANGE_STRADDLES)
    {
        return TYPED_STRADDLES;
    }
    if (counted.z == RANGE_NOT_GIVEN)
    {
        return TYPED_NOT_GIVEN;
    }
    if ((counted.x & (size - 1u)) != 0u)
    {
        return TYPED_UNALIGNED;
    }
    uint mask = size == 1u ? 0xffu : size == 2u ? 0xffffu : 0xffffffffu;
    // Each channel's dword, bits and mask, found before any is written.
    uint2 places[4] = { uint2(0u, PLACE_NOT_GIVEN), uint2(0u, PLACE_NOT_GIVEN),
        uint2(0u, PLACE_NOT_GIVEN), uint2(0u, PLACE_NOT_GIVEN) };
    uint values[4] = { 0u, 0u, 0u, 0u };
    uint masks[4] = { 0u, 0u, 0u, 0u };
    // Unrolled to its four channels, as typed_lane's: it indexes a vector.
    [unroll] for (uint c = 0u; c < 4u; c++)
    {
        if (c >= count)
        {
            break;
        }
        uint2 at = add_pair(counted.xy, c * size);
        uint2 place = mem_place(uint2(at.x & ~3u, at.y));
        if (place.y == PLACE_NOT_GIVEN)
        {
            return TYPED_NOT_GIVEN;
        }
        uint2 bits = typed_stored(data[c], facts);
        if (bits.y == 0u)
        {
            return TYPED_VALUE;
        }
        places[c] = place;
        values[c] = channel_placed(bits.x, at.x & 3u);
        masks[c] = channel_placed(mask, at.x & 3u);
    }
    // Written after the channel loop, by constant indices, in channel
    // order: FXC refuses the program's lane loop around atomics inside the
    // unrolled loop (X3531, can't unroll loops marked with loop attribute).
    if (writing)
    {
        memory_merge(places[0], values[0], masks[0]);
        if (count > 1u)
        {
            memory_merge(places[1], values[1], masks[1]);
        }
        if (count > 2u)
        {
            memory_merge(places[2], values[2], masks[2]);
        }
        if (count > 3u)
        {
            memory_merge(places[3], values[3], masks[3]);
        }
    }
    return 0u;
}
