
// The typed stores of the packed and the scaled formats, added with
// packed.hlsl after store.hlsl.

// The bits each channel, of `bits` bits, stores of `data` as `number`, with
// `held` whether field_channels gives `data` back from them, as typed_stored
// (anaconda_wave::memory::Typed::stored). The candidate is the nearest bits;
// of a float, which has no sign, the only ones. A plain format's hold all.
uint4 fields_stored(uint4 data, uint4 bits, uint number, out bool4 held)
{
    uint4 mask = (1u << bits) - 1u;
    float4 f = asfloat(data);
    float4 high = float4(number == TYPED_SNORM ? mask >> 1u : mask);
    float4 low = number == TYPED_SNORM ? -high : 0.0;
    uint4 norm = asuint((int4)clamp(round(f * high), low, high));
    // A subnormal half float is its fraction times 2^-24.
    uint4 normal = (data - (HALF_TO_FLOAT_BIAS << FLOAT_FRACTION_BITS)) >> HALF_DROPPED_BITS;
    bool4 subnormal = data < ((HALF_TO_FLOAT_BIAS + 1u) << FLOAT_FRACTION_BITS);
    uint4 half_float = either(subnormal, (uint4)(f * 16777216.0), normal);
    half_float = either(data == FLOAT_INFINITY, HALF_INFINITY, half_float);
    uint4 candidate = mask & (number == TYPED_UINT || number == TYPED_SINT ? data
        : number == TYPED_FLOAT ? half_float >> (15u - bits)
        : number == TYPED_UNORM || number == TYPED_SNORM ? norm
        : asuint((int4)f));
    // Only no bits set give 0, and a channel the format lacks stores none.
    // Said apart, so that FXC drops the channels an instruction has not.
    uint4 stored = either(bits == 0u, 0u, data);
    bool4 none = stored == 0u;
    held = either(none, 0u, field_channels(candidate, bits, number)) == stored;
    return either(none, 0u, candidate);
}

// One lane's typed store of any format: typed_store's, which places a packed
// or a scaled format's element as the format it is moved as, given 0s, and
// what it found is then given the channels' own bits.
uint packed_typed_store(uint first, uint facts, bool indexed, uint index, uint2 offset, uint soffset,
    uint4 data, out uint2 places[4], out uint values[4], out uint masks[4])
{
    bool plain = (facts >> TYPED_BITS_SHIFT) == 0u;
    // A mask, not a choice: FXC takes half as long again on the choice.
    uint code = typed_store(first, moved_as(facts), indexed, index, offset, soffset,
        data & (plain ? 0xffffffffu : 0u), places, values, masks);
    uint4 bits = field_bits(facts);
    bool4 held;
    uint4 fields = fields_stored(data, bits, (facts >> TYPED_NUMBER_SHIFT) & TYPED_FIELD_MASK, held);
    if (is_packed(facts))
    {
        uint4 shifted = fields << field_shifts(bits);
        fields.x = shifted.x | shifted.y | shifted.z | shifted.w;
        held.x = all(held);
    }
    // A channel has a mask where it is placed, whose lowest bit is its own;
    // one before the first that is not placed is refused first.
    bool refused = false;
    [unroll] for (uint c = 0u; c < 4u; c++)
    {
        uint lowest = masks[c] & (0u - masks[c]);
        values[c] = plain ? values[c] : fields[c] * lowest;
        refused = refused || (lowest != 0u && !held[c]);
    }
    return refused ? TYPED_VALUE : code;
}
