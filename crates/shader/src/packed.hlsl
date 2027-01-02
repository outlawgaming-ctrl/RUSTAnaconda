
// The typed loads of the packed and the scaled formats
// (anaconda_wave::memory::Typed), added after the prelude to a program the
// first time one of its instructions may meet one. typed_lane moves an
// element of one as a format it does read, and the channels are made here.
// Past a plain format's, the facts of one hold the bits of each channel
// (TYPED_BITS_SHIFT), which a plain format's leave 0.

// The bits of each channel of format `facts`: 0 past its last, and for
// every channel of a plain format.
uint4 field_bits(uint facts)
{
    return (facts >> (TYPED_BITS_SHIFT + TYPED_BITS_WIDTH * uint4(0u, 1u, 2u, 3u))) & ((1u << TYPED_BITS_WIDTH) - 1u);
}

// Where each of the channels of `bits` bits starts in a packed dword.
uint4 field_shifts(uint4 bits)
{
    return uint4(0u, bits.x, bits.x + bits.y, bits.x + bits.y + bits.z);
}

// Whether an element of format `facts` is one dword of several fields.
bool is_packed(uint facts)
{
    return (facts >> TYPED_BITS_SHIFT) != 0u && (facts & TYPED_SIZE_LOG) == 2u;
}

// The facts of the format an element of format `facts` is moved as: a packed
// one as its dword, a scaled one as its unsigned integers.
uint moved_as(uint facts)
{
    uint integers = (facts & ((1u << TYPED_NUMBER_SHIFT) - 1u)) | (TYPED_UINT << TYPED_NUMBER_SHIFT);
    return (facts >> TYPED_BITS_SHIFT) == 0u ? facts : is_packed(facts) ? TYPED_DWORD : integers;
}

// `facts` for a d16 load, 0 where it is refused (Typed::loaded).
uint d16_loaded(uint facts)
{
    return field_bits(facts).x == 16u ? 0u : facts;
}

// `yes` where `which`, else `no`: HLSL 2021 has no choice by a vector.
uint4 either(bool4 which, uint4 yes, uint4 no)
{
    return uint4(which.x ? yes.x : no.x, which.y ? yes.y : no.y, which.z ? yes.z : no.z, which.w ? yes.w : no.w);
}

// The dwords the `bits` bits `raw` of each channel (2, 8, 10, 11 or 16 of
// them, or 0 of a channel the format lacks) give as `number`, a float NaN an
// infinity (Typed::channel). The four are made at once, as FXC takes one
// operation on a vector for about as long as one on a number.
uint4 field_channels(uint4 raw, uint4 bits, uint number)
{
    bool is_float = number == TYPED_FLOAT;
    bool norm = number == TYPED_UNORM || number == TYPED_SNORM;
    bool is_signed = number == TYPED_SINT || number == TYPED_SNORM || number == TYPED_SSCALED;
    uint4 sign = 1u << (bits - 1u);
    uint4 whole = is_signed ? (raw ^ sign) - sign : raw;
    uint4 float_sign = whole & FLOAT_SIGN;
    // A float of 11 or 10 bits is a half float less its sign and last bits,
    // and a subnormal half float is its fraction times 2^-24.
    uint4 half_float = raw << (15u - bits);
    uint4 exponent = half_float >> HALF_FRACTION_BITS;
    uint4 fraction = half_float & HALF_FRACTION;
    uint4 magnitude = is_float ? fraction : either(float_sign != 0u, 0u - whole, whole);
    uint4 wide = number == TYPED_SNORM ? bits - 1u : bits;
    uint4 width = is_float ? HALF_FRACTION_BITS : wide;
    // The magnitude's `width` digits at the top of a dword, its first 1 at
    // the very top. A quotient by 2^width - 1 has those digits repeated, so
    // that none is a tie (norm_quotient, prelude); the 25 read here are in the
    // first three of 9 or 10.
    uint4 digits = magnitude << (32u - width);
    uint4 zeros = 0u;
    [unroll] for (uint count = 8u; count != 0u; count >>= 1u)
    {
        bool4 by = (digits >> (32u - count)) == 0u;
        digits = either(by, digits << count, digits);
        zeros += either(by, count, 0u);
    }
    uint4 repeated = digits | (digits >> width) | (digits >> (2u * width));
    repeated = either(width == 2u, (digits >> 30u) * 0x55555555u, repeated);
    digits = norm ? repeated : digits;
    uint4 place = is_float ? width - 24u : width;
    uint4 top = FLOAT_BIAS - 1u - zeros + (norm ? 0u : place);
    uint4 made = (top << FLOAT_FRACTION_BITS) + (digits >> 8u) - FLOAT_MIN_NORMAL + ((digits >> 7u) & 1u);
    made = norm ? either(magnitude >= (1u << width) - 1u, FLOAT_ONE, made) : made;
    made = either(magnitude == 0u, 0u, made);
    uint4 normal = ((exponent + HALF_TO_FLOAT_BIAS) << FLOAT_FRACTION_BITS) | (fraction << HALF_DROPPED_BITS);
    normal = either(exponent == HALF_EXPONENT, FLOAT_INFINITY, normal);
    made = is_float ? either(exponent == 0u, made, normal) : made;
    return number == TYPED_UINT || number == TYPED_SINT ? whole : float_sign | made;
}

// One lane's typed load of any format: typed_lane's, where a packed or a
// scaled format's channels are made of what it loads.
uint packed_lane(uint first, uint facts, bool indexed, uint index, uint2 offset, uint4 selects,
    bool selects_one, out uint4 result)
{
    bool plain = (facts >> TYPED_BITS_SHIFT) == 0u;
    uint4 in_order = uint4(SELECT_X, SELECT_X + 1u, SELECT_X + 2u, SELECT_X + 3u);
    uint4 loaded;
    uint code = typed_lane(first, moved_as(facts), indexed, index, offset, plain ? selects : in_order,
        selects_one, loaded);
    uint number = (facts >> TYPED_NUMBER_SHIFT) & TYPED_FIELD_MASK;
    uint4 bits = field_bits(facts);
    uint4 raw = is_packed(facts) ? (loaded.x >> field_shifts(bits)) & ((1u << bits) - 1u) : loaded;
    uint4 channels = field_channels(raw, bits, number);
    bool found_nan = number == TYPED_FLOAT && any((raw << (15u - bits)) > HALF_INFINITY);
    uint one = number == TYPED_UINT || number == TYPED_SINT ? 1u : FLOAT_ONE;
    // An element out of range or refused loads 0s, and a channel of 0s is 0.
    [unroll] for (uint j = 0u; j < 4u; j++)
    {
        uint chosen = selects[j];
        uint made = chosen == SELECT_ZERO ? 0u : chosen == SELECT_ONE ? one : channels[chosen & 3u];
        result[j] = plain ? loaded[j] : made;
    }
    return !plain && found_nan ? TYPED_HALF_NAN : code;
}
