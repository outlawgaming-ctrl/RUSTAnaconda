
// Arithmetic of doubles (anaconda_wave::double), added after the prelude to a
// program the first time one of its instructions is one. A double is its low
// dword and its high one. As single floats (float.hlsl), they are worked out on
// the bits, so that no host need have doubles. Every function sets `why` to 0
// or to the refusal its values bring: FLOAT_NAN, FLOAT_DENORMAL or this one.
static const uint DOUBLE_NARROWED = 3u;

// Of the high dword: an infinity's magnitude, the smallest normal's, which is
// also the leading one of a significand, and the fraction's bits there.
static const uint DOUBLE_INFINITY = 0x7ff00000u;
static const uint DOUBLE_MIN_NORMAL = 0x00100000u;
static const uint DOUBLE_HIGH_BITS = 20u;
static const uint DOUBLE_EXPONENT_MAX = 0x7ffu;
// The exponent field of the first doubles that are all whole numbers.
static const int DOUBLE_WHOLE = 1023 + 52;

uint2 double_modified(uint2 a, bool absolute, bool negated)
{
    return uint2(a.x, float_modified(a.y, absolute, negated));
}

uint2 double_magnitude(uint2 a) { return uint2(a.x, float_magnitude(a.y)); }

uint double_exponent(uint2 a) { return (a.y >> DOUBLE_HIGH_BITS) & DOUBLE_EXPONENT_MAX; }

// The 53 bits of a significand, leading one included; of a zero, none.
uint2 double_significand(uint2 a)
{
    uint leading = nonzero(double_magnitude(a)) ? DOUBLE_MIN_NORMAL : 0u;
    return uint2(a.x, (a.y & (DOUBLE_MIN_NORMAL - 1u)) | leading);
}

bool double_is_nan(uint2 a) { return less_64(uint2(0u, DOUBLE_INFINITY), double_magnitude(a)); }

bool double_is_denormal(uint2 a)
{
    uint2 magnitude = double_magnitude(a);
    return nonzero(magnitude) && magnitude.y < DOUBLE_MIN_NORMAL;
}

// The refusal for inputs outside the domain: a NaN first, then a denormal.
uint double_admit(uint2 a, uint2 b)
{
    if (double_is_nan(a) || double_is_nan(b)) { return FLOAT_NAN; }
    return double_is_denormal(a) || double_is_denormal(b) ? FLOAT_DENORMAL : 0u;
}

// Bits a significand is moved up by before a sum, for what the alignment
// shifts out, and those of 64 a double does not keep.
static const uint DOUBLE_GUARD_BITS = 3u;
static const uint DOUBLE_ROUND_BITS = 11u;
static const uint DOUBLE_ROUND_TIE = 1u << (DOUBLE_ROUND_BITS - 1u);

uint2 v_add_f64(uint2 a, uint2 b, bool toward_zero, out uint why)
{
    why = double_admit(a, b);
    if (why != 0u) { return a; }
    // The larger magnitude first.
    if (less_64(double_magnitude(a), double_magnitude(b)))
    {
        uint2 larger = b;
        b = a;
        a = larger;
    }
    bool apart = float_magnitude(a.y ^ b.y) != (a.y ^ b.y);
    uint sign = a.y & FLOAT_SIGN;
    uint field = double_exponent(a);
    uint below = field - double_exponent(b);
    if (field == DOUBLE_EXPONENT_MAX)
    {
        why = apart && below == 0u ? FLOAT_NAN : 0u;
        return a;
    }
    uint2 upper = shift_left_64(double_significand(a), DOUBLE_GUARD_BITS);
    uint2 lower = shift_right_sticky_64(
        shift_left_64(double_significand(b), DOUBLE_GUARD_BITS), below);
    uint2 sum = apart ? subtract_64(upper, lower) : add_64(upper, lower);
    // A zero difference is +0.
    if (!nonzero(sum)) { return uint2(0u, apart ? 0u : sign); }
    uint zeros = sum.y == 0u ? 32u + leading_zeros(sum.x) : leading_zeros(sum.y);
    sum = shift_left_64(sum, zeros);
    // The leading one is bit 63, and was the bit of `field` at 8 zeros.
    int moved = int(field) + 8 - int(zeros);
    if (moved < 1) { why = FLOAT_DENORMAL; return a; }
    uint2 kept = shift_right_64(sum, DOUBLE_ROUND_BITS);
    uint rest = sum.x & (2u * DOUBLE_ROUND_TIE - 1u);
    bool odd = (kept.x & 1u) != 0u;
    bool up = !toward_zero && (rest > DOUBLE_ROUND_TIE || (rest == DOUBLE_ROUND_TIE && odd));
    // The leading one adds one to the exponent field, and a carry another.
    kept.y += uint(moved - 1) << DOUBLE_HIGH_BITS;
    kept = add_64(kept, uint2(up ? 1u : 0u, 0u));
    if (kept.y >= DOUBLE_INFINITY)
    {
        kept = toward_zero ? uint2(0xffffffffu, DOUBLE_INFINITY - 1u) : uint2(0u, DOUBLE_INFINITY);
    }
    why = kept.x == 0u && kept.y == DOUBLE_MIN_NORMAL ? FLOAT_DENORMAL : 0u;
    return uint2(kept.x, sign | kept.y);
}

// The single float of `a`, in the low dword.
uint2 v_cvt_f32_f64(uint2 a, bool toward_zero, out uint why)
{
    why = double_admit(a, a);
    uint sign = a.y & FLOAT_SIGN;
    uint field = double_exponent(a);
    if (why != 0u || !nonzero(double_magnitude(a))) { return uint2(sign, 0u); }
    if (field == DOUBLE_EXPONENT_MAX) { return uint2(sign | FLOAT_INFINITY, 0u); }
    uint single = float_pack_64(sign, double_significand(a), int(field) - DOUBLE_WHOLE, why);
    // The bits of the fraction a single float has not got.
    bool exact = (a.x & 0x1fffffffu) == 0u && !float_is_infinite(single);
    if (why == 0u && toward_zero && !exact) { why = DOUBLE_NARROWED; }
    return uint2(single, 0u);
}
