
// A typed store's helpers (anaconda_wave::store, Wave64::typed_targets
// and typed_write), added after the prelude to a program lowered with
// writable memory, or to a pixel's that stores, the first time one of its
// instructions is a typed store. They write through memory_merge
// (compute.rs).

// The bits each channel, of `bits` bits, stores of `data` as `number`, with
// `held` whether field_channels gives `data` back from them
// (anaconda_wave::memory::Typed::stored). The candidate is the nearest bits;
// an exact value's nearest is the same in single and double floats.
uint4 fields_stored(uint4 data, uint4 bits, uint number, out bool4 held)
{
    uint4 mask = 0xffffffffu >> (32u - bits);
    float4 f = asfloat(data);
    float4 high = float4(number == TYPED_SNORM ? mask >> 1u : mask);
    float4 low = number == TYPED_SNORM ? -high : 0.0;
    uint4 norm = asuint((int4)clamp(round(f * high), low, high));
    // A subnormal half float is its fraction times 2^-24.
    uint4 magnitude = data & ~FLOAT_SIGN;
    uint4 normal = (magnitude - (HALF_TO_FLOAT_BIAS << FLOAT_FRACTION_BITS)) >> HALF_DROPPED_BITS;
    bool4 subnormal = magnitude < ((HALF_TO_FLOAT_BIAS + 1u) << FLOAT_FRACTION_BITS);
    uint4 half_float = either(subnormal, (uint4)(asfloat(magnitude) * 16777216.0), normal);
    half_float = either(magnitude == FLOAT_INFINITY, HALF_INFINITY, half_float) | ((data >> 16u) & HALF_SIGN);
    uint4 candidate = mask & (number == TYPED_UINT || number == TYPED_SINT || bits.x == 32u ? data
        : number == TYPED_FLOAT ? half_float >> (15u - min(bits, 15u))
        : number == TYPED_UNORM || number == TYPED_SNORM ? norm
        : asuint((int4)f));
    // Only no bits set give 0, and a channel the format lacks stores none.
    // Said apart, so that FXC drops the channels an instruction has not.
    uint4 stored = either(bits == 0u, 0u, data);
    bool4 none = stored == 0u;
    held = either(none, 0u, field_channels(candidate, bits, number)) == stored;
    return either(none, 0u, candidate);
}

// One lane's typed store: the element of format `facts` at byte `offset`
// (a pair) with the SGPR offset `soffset` added, of record `index` when
// `indexed`, through the descriptor at SGPR `first`, its channels made
// from `data`. Gives 0, or the first TYPED_ code that applies: an
// out-of-range element gives 0 and is not written. Writes only when
// `writing`, each channel's bytes in channel order, which a program asks
// once no lane is refused, so a refused store writes nothing.
uint typed_store(uint first, uint facts, bool indexed, uint index, uint2 offset, uint soffset,
    uint4 data, bool writing)
{
    uint4 bits = typed_bits(facts);
    bool packed = is_packed(facts, bits);
    bool4 held;
    uint4 fields = fields_stored(data, bits, typed_number(facts), held);
    if (packed)
    {
        uint4 shifted = fields << field_shifts(bits);
        fields.x = shifted.x | shifted.y | shifted.z | shifted.w;
        held.x = all(held);
    }
    uint size = typed_channel_bytes(facts);
    uint count = packed ? 1u : typed_channels(facts);
    uint3 element = typed_at(first, size * count, indexed, index, add_pair(offset, soffset));
    uint3 uncounted = typed_at(first, size * count, indexed, index, offset);
    // One exit, no return inside the channel loop: with early returns,
    // WARP gave a lane's code as nonzero to its test and as 0 to the sum
    // after it.
    uint code = element.z != uncounted.z ? TYPED_SOFFSET : element_refused(element, size, 0u);
    bool placing = code == 0u && element.z == RANGE_IN;
    uint mask = 0xffffffffu >> (32u - 8u * size);
    // Each channel is moved to x, not named by `c`, as in typed_lane.
    [loop] for (uint c = 0u; c < 4u; c++)
    {
        if (placing && code == 0u && c < count)
        {
            uint2 at = add_pair(element.xy, c * size);
            uint2 place = mem_place(uint2(at.x & ~3u, at.y));
            code = place.y == PLACE_NOT_GIVEN ? TYPED_NOT_GIVEN : held.x ? 0u : TYPED_VALUE;
            if (writing)
            {
                // By constant shifts, as in typed_lane.
                uint2 placed = uint2(fields.x, mask);
                placed = (at.x & 1u) != 0u ? placed << 8u : placed;
                placed = (at.x & 2u) != 0u ? placed << 16u : placed;
                memory_merge(place, placed.x, placed.y);
            }
        }
        fields = fields.yzww;
        held = held.yzww;
    }
    return code;
}
