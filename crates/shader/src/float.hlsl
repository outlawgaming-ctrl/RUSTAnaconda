// The software single floats every lowered program and the setup geometry
// entry use (docs/shader-draw-form.md §11.5): integer arithmetic on the
// bits, with no state, so a geometry entry includes this text alone. The
// writer puts the float refusal and relation constants (FLOAT_NAN ...,
// FLOAT_LESS ...) above it.

bool nonzero(uint2 value)
{
    return (value.x | value.y) != 0u;
}

// Zero bits above the highest set bit of a value that is not zero.
uint leading_zeros(uint value)
{
    uint zeros = 0u;
    if ((value & 0xffff0000u) == 0u) { zeros += 16u; value <<= 16u; }
    if ((value & 0xff000000u) == 0u) { zeros += 8u; value <<= 8u; }
    if ((value & 0xf0000000u) == 0u) { zeros += 4u; value <<= 4u; }
    if ((value & 0xc0000000u) == 0u) { zeros += 2u; value <<= 2u; }
    if ((value & 0x80000000u) == 0u) { zeros += 1u; }
    return zeros;
}

// 64-bit shifts by the low 6 bits of `amount`, as the hardware reads them.
// The float helpers and what they call have one return each: FXC inlines
// every call, and early returns made run 127's 17 inlined fused
// multiply-adds take 18 s to compile.
uint2 shift_left_64(uint2 value, uint amount)
{
    amount &= 63u;
    uint2 shifted = uint2(0u, value.x << (amount - 32u));
    if (amount == 0u)
    {
        shifted = value;
    }
    else if (amount < 32u)
    {
        shifted = uint2(value.x << amount, (value.y << amount) | (value.x >> (32u - amount)));
    }
    return shifted;
}

uint2 shift_right_64(uint2 value, uint amount)
{
    amount &= 63u;
    uint2 shifted = uint2(value.y >> (amount - 32u), 0u);
    if (amount == 0u)
    {
        shifted = value;
    }
    else if (amount < 32u)
    {
        shifted = uint2((value.x >> amount) | (value.y << (32u - amount)), value.y >> amount);
    }
    return shifted;
}

bool is_nan(uint bits) { return (bits & 0x7fffffffu) > 0x7f800000u; }

// --- Single floats, one lane, in integers ----------------------------------
//
// What anaconda-wave's float module gives, worked out here on the bits:
// no host float type, compare or conversion is used, so no compiler
// folding, host denormal mode or host rounding can change a result. The
// algorithms are the IEEE 754 definitions of each operation, rounded to
// nearest with ties to even.
//
// Every function sets `why` to 0, or to the float refusal (FLOAT_NAN ...)
// its values bring; its result then means nothing.

static const uint FLOAT_SIGN = 0x80000000u;
static const uint FLOAT_INFINITY = 0x7f800000u;
// The smallest normal's magnitude, and the leading one of a significand.
static const uint FLOAT_MIN_NORMAL = 0x00800000u;
static const uint FLOAT_ONE = 0x3f800000u;
static const uint FLOAT_HALF = 0x3f000000u;
static const uint FLOAT_FRACTION = 0x007fffffu;
static const uint FLOAT_FRACTION_BITS = 23u;
static const uint FLOAT_EXPONENT_MAX = 0xffu;
// The exponent field of 1.0.
static const uint FLOAT_BIAS = 127u;
// The exponent field of the first floats that are all whole numbers.
static const uint FLOAT_WHOLE = FLOAT_BIAS + FLOAT_FRACTION_BITS;

uint float_magnitude(uint bits) { return bits & ~FLOAT_SIGN; }
bool float_is_zero(uint bits) { return float_magnitude(bits) == 0u; }
bool float_is_infinite(uint bits) { return float_magnitude(bits) == FLOAT_INFINITY; }

bool is_denormal(uint bits)
{
    return !float_is_zero(bits) && float_magnitude(bits) < FLOAT_MIN_NORMAL;
}

uint float_exponent(uint bits) { return (bits >> FLOAT_FRACTION_BITS) & FLOAT_EXPONENT_MAX; }

// The 24 bits of a normal float's significand, leading one included.
uint float_significand(uint bits) { return (bits & FLOAT_FRACTION) | FLOAT_MIN_NORMAL; }

// A source with its modifiers: the absolute value first, then the negation.
uint float_modified(uint bits, bool absolute, bool negated)
{
    if (absolute) { bits &= ~FLOAT_SIGN; }
    return negated ? bits ^ FLOAT_SIGN : bits;
}

// The refusal for inputs outside the domain: a NaN first, then a denormal.
// A value an opcode does not read is given as 0.
uint float_admit(uint a, uint b, uint c)
{
    if (is_nan(a) || is_nan(b) || is_nan(c)) { return FLOAT_NAN; }
    if (is_denormal(a) || is_denormal(b) || is_denormal(c)) { return FLOAT_DENORMAL; }
    return 0u;
}

// A sum that is one of its inputs: refused at the smallest normal, as
// every sum is (a minimum, maximum or median gives an input as it was).
uint float_kept(uint bits, out uint why)
{
    why = float_magnitude(bits) == FLOAT_MIN_NORMAL ? FLOAT_DENORMAL : 0u;
    return bits;
}

// A float result as output modifier `omod` leaves it (float::Output): one
// or two steps of the exponent up (1 and 2), or one down (3). No NaN and no
// denormal reaches it.
uint float_output(uint bits, uint omod, out uint why)
{
    why = 0u;
    uint magnitude = float_magnitude(bits);
    if (magnitude == 0u) { return 0u; }
    bool halved = omod == 3u;
    if (magnitude == FLOAT_INFINITY)
    {
        why = halved ? FLOAT_HALVED_INFINITY : 0u;
        return bits;
    }
    uint scaled = halved
        ? magnitude - FLOAT_MIN_NORMAL
        : magnitude + omod * FLOAT_MIN_NORMAL;
    if (halved && scaled <= FLOAT_MIN_NORMAL) { why = FLOAT_DENORMAL; }
    return (bits & FLOAT_SIGN) | min(scaled, FLOAT_INFINITY);
}

// A float result clamped to 0..1; no NaN reaches it.
uint float_clamp(uint bits, out uint why)
{
    why = 0u;
    if (bits == FLOAT_SIGN) { why = FLOAT_SIGNED_ZERO; return 0u; }
    if ((bits & FLOAT_SIGN) != 0u) { return 0u; }
    return min(bits, FLOAT_ONE);
}

// `value` shifted right by any amount, with bit 0 also set when a set bit
// was shifted out: the bit that says the true value is a little more.
uint shift_right_sticky(uint value, uint amount)
{
    if (amount == 0u) { return value; }
    if (amount >= 32u) { return value != 0u ? 1u : 0u; }
    return (value >> amount) | ((value << (32u - amount)) != 0u ? 1u : 0u);
}

uint2 shift_right_sticky_64(uint2 value, uint amount)
{
    // 63 for 64 and more: all but the top bit go, and the top bit is lost
    // into the sticky bit with them.
    uint2 shifted = shift_right_64(value, min(amount, 63u));
    uint2 back = shift_left_64(shifted, min(amount, 63u));
    bool lost = back.x != value.x || back.y != value.y;
    uint2 sticky = uint2(shifted.x | (lost ? 1u : 0u), shifted.y);
    if (amount >= 64u)
    {
        sticky = uint2(nonzero(value) ? 1u : 0u, 0u);
    }
    return sticky;
}

uint2 add_64(uint2 a, uint2 b)
{
    uint low = a.x + b.x;
    return uint2(low, a.y + b.y + (low < a.x ? 1u : 0u));
}

uint2 subtract_64(uint2 a, uint2 b)
{
    return uint2(a.x - b.x, a.y - b.y - (a.x < b.x ? 1u : 0u));
}

bool less_64(uint2 a, uint2 b)
{
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

// A limb of a product: half a dword.
static const uint LIMB_BITS = 16u;
static const uint LIMB = (1u << LIMB_BITS) - 1u;

// The 64-bit product of two dwords, from 16-bit limbs.
uint2 multiply_32(uint a, uint b)
{
    uint a_low = a & LIMB;
    uint a_high = a >> LIMB_BITS;
    uint b_low = b & LIMB;
    uint b_high = b >> LIMB_BITS;
    uint low = a_low * b_low;
    uint first = a_low * b_high;
    uint middle = first + a_high * b_low;
    // The two middle products may carry out of a dword: 2^48 of the product.
    uint carried = middle < first ? (1u << LIMB_BITS) : 0u;
    uint sum = low + (middle << LIMB_BITS);
    return uint2(sum, a_high * b_high + (middle >> LIMB_BITS) + carried + (sum < low ? 1u : 0u));
}

// The high dword of the product of two unsigned dwords.
uint v_mul_hi_u32(uint a, uint b) { return multiply_32(a, b).y; }

// Bits of a 32-bit significand below the 24 a float keeps, and their
// value when the significand is half way between two floats.
static const uint FLOAT_ROUND_BITS = 8u;
static const uint FLOAT_ROUND_TIE = 1u << (FLOAT_ROUND_BITS - 1u);

// The float nearest `significand` * 2^`exponent`, ties to even, with
// `sign`. The significand is not zero; its bit 0 may be a sticky bit when
// at least 26 bits are above it. A result at or below the smallest normal
// is refused: that covers every value too small for a normal float,
// whichever way the hardware would round it.
// To odd, it is instead the float below, its last bit set when anything is
// lost: what a second rounding to fewer bits then takes for the value.
uint float_round_pack_as(uint sign, int exponent, uint significand, bool to_odd, out uint why)
{
    uint zeros = leading_zeros(significand);
    significand <<= zeros;
    // The leading one is bit 31: 24 bits are kept and the rest decide the
    // rounding.
    int field = exponent - int(zeros) + 31 + int(FLOAT_BIAS);
    uint kept = significand >> FLOAT_ROUND_BITS;
    uint rest = significand & (2u * FLOAT_ROUND_TIE - 1u);
    bool odd = (kept & 1u) != 0u;
    if (to_odd) { kept |= rest != 0u ? 1u : 0u; }
    else if (rest > FLOAT_ROUND_TIE || (rest == FLOAT_ROUND_TIE && odd)) { kept += 1u; }
    if (kept == 2u * FLOAT_MIN_NORMAL)
    {
        kept = FLOAT_MIN_NORMAL;
        field += 1;
    }
    bool infinite = field >= int(FLOAT_EXPONENT_MAX);
    bool denormal = !infinite && (field < 1 || (field == 1 && kept == FLOAT_MIN_NORMAL));
    why = denormal ? FLOAT_DENORMAL : 0u;
    uint packed = sign | (uint(field) << FLOAT_FRACTION_BITS) | (kept & FLOAT_FRACTION);
    return infinite ? sign | FLOAT_INFINITY : denormal ? 0u : packed;
}

uint float_round_pack(uint sign, int exponent, uint significand, out uint why)
{
    return float_round_pack_as(sign, exponent, significand, false, why);
}

// Bits a significand is moved up by before a sum, to keep what an
// alignment shifts out.
static const uint FLOAT_GUARD_BITS = 7u;

// a + b, rounded to nearest or to odd (float_round_pack_as).
uint float_sum(uint a, uint b, bool to_odd, out uint why)
{
    why = float_admit(a, b, 0u);
    uint result = 0u;
    if (why != 0u)
    {
    }
    else if (float_is_infinite(a) || float_is_infinite(b))
    {
        if (float_is_infinite(a) && float_is_infinite(b) && a != b)
        {
            why = FLOAT_NAN;
        }
        else
        {
            result = float_is_infinite(a) ? a : b;
        }
    }
    // A sum of zeros is -0 only when both are.
    else if (float_is_zero(a) && float_is_zero(b))
    {
        result = a & b;
    }
    else if (float_is_zero(a) || float_is_zero(b))
    {
        result = float_kept(float_is_zero(a) ? b : a, why);
    }
    else
    {
        // The larger magnitude first: the result has its sign.
        if (float_magnitude(a) < float_magnitude(b))
        {
            uint swapped = a;
            a = b;
            b = swapped;
        }
        uint larger = float_significand(a) << FLOAT_GUARD_BITS;
        uint smaller = shift_right_sticky(float_significand(b) << FLOAT_GUARD_BITS,
                                          float_exponent(a) - float_exponent(b));
        uint sum = ((a ^ b) & FLOAT_SIGN) == 0u ? larger + smaller : larger - smaller;
        int exponent = int(float_exponent(a)) - int(FLOAT_WHOLE + FLOAT_GUARD_BITS);
        // An exact zero difference is +0.
        if (sum != 0u)
        {
            result = float_round_pack_as(a & FLOAT_SIGN, exponent, sum, to_odd, why);
        }
    }
    return result;
}
uint float_add(uint a, uint b, out uint why) { return float_sum(a, b, false, why); }

// Bits of a 48-bit product below its top 32.
static const uint PRODUCT_LOW_BITS = 16u;

uint float_mul(uint a, uint b, out uint why)
{
    why = float_admit(a, b, 0u);
    uint sign = (a ^ b) & FLOAT_SIGN;
    bool zero = float_is_zero(a) || float_is_zero(b);
    uint result = 0u;
    if (why != 0u)
    {
    }
    else if (float_is_infinite(a) || float_is_infinite(b))
    {
        why = zero ? FLOAT_NAN : 0u;
        result = sign | FLOAT_INFINITY;
    }
    else if (zero)
    {
        result = sign;
    }
    else
    {
        uint2 product = multiply_32(float_significand(a), float_significand(b));
        // The top 32 of its 48 bits, the 16 below as the sticky bit.
        uint significand = shift_right_sticky_64(product, PRODUCT_LOW_BITS).x;
        int exponent = int(float_exponent(a)) + int(float_exponent(b))
            - int(2u * FLOAT_WHOLE - PRODUCT_LOW_BITS);
        result = float_round_pack(sign, exponent, significand, why);
    }
    return result;
}

// Bits the product and the addend of a fused multiply-add are moved up by,
// to bit 62 of a 64-bit sum: the lower of the two is shifted down to the
// other, and only a value far below the other loses bits to the sticky
// bit.
static const uint FMA_PRODUCT_SHIFT = 15u;
static const uint FMA_ADDEND_SHIFT = 39u;

// a * b + c, rounded once, to nearest or to odd (float_round_pack_as).
uint float_fused(uint a, uint b, uint c, bool to_odd, out uint why)
{
    why = float_admit(a, b, c);
    uint product_sign = (a ^ b) & FLOAT_SIGN;
    uint addend_sign = c & FLOAT_SIGN;
    bool zero = float_is_zero(a) || float_is_zero(b);
    uint result = 0u;
    if (why != 0u)
    {
    }
    else if (float_is_infinite(a) || float_is_infinite(b))
    {
        why = zero || (float_is_infinite(c) && addend_sign != product_sign) ? FLOAT_NAN : 0u;
        result = product_sign | FLOAT_INFINITY;
    }
    else if (float_is_infinite(c))
    {
        result = c;
    }
    // A sum of zeros is -0 only when both are.
    else if (zero && float_is_zero(c))
    {
        result = product_sign & addend_sign;
    }
    else if (zero)
    {
        result = float_kept(c, why);
    }
    else
    {
        uint2 sum = shift_left_64(multiply_32(float_significand(a), float_significand(b)),
                                  FMA_PRODUCT_SHIFT);
        int exponent = int(float_exponent(a)) + int(float_exponent(b))
            - int(2u * FLOAT_WHOLE + FMA_PRODUCT_SHIFT);
        uint sign = product_sign;
        if (!float_is_zero(c))
        {
            // The significand moved up by FMA_ADDEND_SHIFT, 32 of it by place.
            uint2 addend = uint2(0u, float_significand(c) << (FMA_ADDEND_SHIFT - 32u));
            int addend_exponent = int(float_exponent(c)) - int(FLOAT_WHOLE + FMA_ADDEND_SHIFT);
            // The lower of the two is shifted down to the other, by one call.
            bool product_higher = exponent > addend_exponent;
            uint2 higher = product_higher ? sum : addend;
            uint2 lower = shift_right_sticky_64(product_higher ? addend : sum,
                                                uint(abs(exponent - addend_exponent)));
            uint2 product = product_higher ? higher : lower;
            addend = product_higher ? lower : higher;
            exponent = max(exponent, addend_exponent);
            if (product_sign == addend_sign)
            {
                sum = add_64(product, addend);
            }
            else if (less_64(product, addend))
            {
                sum = subtract_64(addend, product);
                sign = addend_sign;
            }
            else
            {
                sum = subtract_64(product, addend);
            }
        }
        // An exact zero difference is +0.
        if (nonzero(sum))
        {
            // The top 32 bits, the rest as the sticky bit.
            uint zeros = sum.y == 0u ? 32u : leading_zeros(sum.y);
            uint2 top = shift_left_64(sum, zeros);
            uint sticky = sum.y == 0u ? 0u : (top.x != 0u ? 1u : 0u);
            result = float_round_pack_as(sign, exponent + 32 - int(zeros), top.y | sticky, to_odd, why);
        }
    }
    return result;
}
uint float_fma(uint a, uint b, uint c, out uint why) { return float_fused(a, b, c, false, why); }

// Whether a and b are zeros of different sign.
bool float_mixed_zeros(uint a, uint b)
{
    return float_is_zero(a) && float_is_zero(b) && a != b;
}

// The refusal for a minimum, maximum or median of two values, or of
// `three`: a NaN, a denormal, then zeros of both signs.
uint float_ordered(uint a, uint b, uint c, bool three)
{
    uint why = float_admit(a, b, three ? c : 0u);
    bool mixed = float_mixed_zeros(a, b)
        || (three && (float_mixed_zeros(a, c) || float_mixed_zeros(b, c)));
    return why != 0u ? why : mixed ? FLOAT_SIGNED_ZERO : 0u;
}

// A number that orders floats that are not NaNs as their values; both
// zeros give 0.
int float_key(uint bits)
{
    return (bits & FLOAT_SIGN) != 0u ? -int(float_magnitude(bits)) : int(bits);
}

// Equal values have equal bits once float_ordered has passed.
uint float_lesser(uint a, uint b) { return float_key(b) < float_key(a) ? b : a; }
uint float_greater(uint a, uint b) { return float_key(a) < float_key(b) ? b : a; }

// How a float is rounded to a whole number.
static const uint ROUND_TOWARD_ZERO = 0u;
static const uint ROUND_DOWN = 1u;
static const uint ROUND_UP = 2u;
static const uint ROUND_NEAREST_EVEN = 3u;

// `a` rounded to a whole number; a zero result has the sign of `a`.
uint float_whole(uint a, uint mode, out uint why)
{
    why = float_admit(a, 0u, 0u);
    uint exponent = float_exponent(a);
    // Whole already, or infinite.
    if (why != 0u || exponent >= FLOAT_WHOLE) { return a; }
    uint sign = a & FLOAT_SIGN;
    bool away = (mode == ROUND_DOWN && sign != 0u) || (mode == ROUND_UP && sign == 0u);
    if (exponent < FLOAT_BIAS)
    {
        // Below 1: zero, or one when rounded away from zero.
        bool one = away || (mode == ROUND_NEAREST_EVEN && float_magnitude(a) > FLOAT_HALF);
        return sign | (one && !float_is_zero(a) ? FLOAT_ONE : 0u);
    }
    // The significand's bit that counts ones; the bits below are the
    // fraction.
    uint unit = 1u << (FLOAT_WHOLE - exponent);
    uint fraction = a & (unit - 1u);
    uint midway = unit >> 1u;
    bool odd = (float_significand(a) & unit) != 0u;
    bool nearer = fraction > midway || (fraction == midway && odd);
    bool up = fraction != 0u && (away || (mode == ROUND_NEAREST_EVEN && nearer));
    // A carry out of the significand is the next exponent.
    return a - fraction + (up ? unit : 0u);
}

// a - floor(a), rounded.
uint float_fraction(uint a, out uint why)
{
    uint whole = float_whole(a, ROUND_DOWN, why);
    if (why != 0u) { return 0u; }
    uint fraction = float_add(a, whole ^ FLOAT_SIGN, why);
    if (why == 0u && fraction == FLOAT_ONE) { why = FLOAT_FRACT_ONE; }
    return fraction;
}

// An integer's magnitude as the nearest float.
uint float_of_integer(uint sign, uint magnitude, out uint why)
{
    why = 0u;
    if (magnitude == 0u) { return 0u; }
    return float_round_pack(sign, 0, magnitude, why);
}

// The exponent field of 2^31.
static const uint FLOAT_I32_END = FLOAT_BIAS + 31u;
// -2^31, the one float of that exponent a signed integer holds.
static const uint FLOAT_I32_FIRST = 0xcf000000u;

// `a` toward zero as a 32-bit integer. A value past the integer's range
// is refused; a denormal gives 0.
uint float_to_integer(uint a, bool is_signed, out uint why)
{
    why = 0u;
    if (is_nan(a))
    {
        why = FLOAT_NAN;
        return 0u;
    }
    uint exponent = float_exponent(a);
    bool negative = (a & FLOAT_SIGN) != 0u;
    if (exponent < FLOAT_BIAS) { return 0u; }
    if (is_signed && a == FLOAT_I32_FIRST) { return FLOAT_SIGN; }
    if (exponent >= (is_signed ? FLOAT_I32_END : FLOAT_I32_END + 1u) || (negative && !is_signed))
    {
        why = FLOAT_OUT_OF_RANGE;
        return 0u;
    }
    uint magnitude = float_significand(a);
    if (exponent >= FLOAT_WHOLE)
    {
        magnitude <<= exponent - FLOAT_WHOLE;
    }
    else
    {
        magnitude >>= FLOAT_WHOLE - exponent;
    }
    return negative ? 0u - magnitude : magnitude;
}

// Quotient and root bits worked out: the 24 kept, a guard bit, and one
// more for a significand whose result has no leading one in the first.
static const uint FLOAT_DIGITS = 26u;

// 1 / a, correctly rounded: the stand-in for the hardware's reciprocal.
uint float_rcp(uint a, out uint why)
{
    why = float_admit(a, 0u, 0u);
    if (why != 0u) { return 0u; }
    uint sign = a & FLOAT_SIGN;
    if (float_is_zero(a)) { return sign | FLOAT_INFINITY; }
    if (float_is_infinite(a)) { return sign; }
    // 2^48 over the significand, a bit a turn.
    uint divisor = float_significand(a);
    uint remainder = FLOAT_MIN_NORMAL;
    uint quotient = 0u;
    [loop] for (uint digit = 0u; digit < FLOAT_DIGITS; digit++)
    {
        quotient <<= 1u;
        if (remainder >= divisor)
        {
            remainder -= divisor;
            quotient |= 1u;
        }
        remainder <<= 1u;
    }
    // 1 / (m * 2^(e - 150)) is (2^48 / m) * 2^(102 - e), 48 being the
    // 23 bits the remainder starts with and the 25 the turns after the
    // first add; one bit more is the sticky bit.
    int exponent = int(FLOAT_WHOLE) - int(FLOAT_FRACTION_BITS + FLOAT_DIGITS)
        - int(float_exponent(a));
    return float_round_pack(sign, exponent, (quotient << 1u) | (remainder != 0u ? 1u : 0u), why);
}

// The square root, correctly rounded: the stand-in for the hardware's.
uint float_sqrt(uint a, out uint why)
{
    why = float_admit(a, 0u, 0u);
    if (why != 0u || float_is_zero(a) || a == FLOAT_INFINITY) { return a; }
    if ((a & FLOAT_SIGN) != 0u)
    {
        why = FLOAT_NAN;
        return 0u;
    }
    // The value as radicand * 2^exponent with an even exponent.
    uint radicand = float_significand(a);
    int exponent = int(float_exponent(a)) - int(FLOAT_WHOLE);
    if ((exponent & 1) != 0)
    {
        radicand <<= 1u;
        exponent -= 1;
    }
    // The root of radicand * 2^26, a bit a turn from two bits of the
    // radicand: its 26 bits first, then zeros.
    uint root = 0u;
    uint remainder = 0u;
    [loop] for (uint digit = 0u; digit < FLOAT_DIGITS; digit++)
    {
        remainder <<= 2u;
        if (digit < FLOAT_DIGITS / 2u)
        {
            remainder |= (radicand >> (FLOAT_DIGITS - 2u - 2u * digit)) & 3u;
        }
        uint trial = (root << 2u) | 1u;
        root <<= 1u;
        if (remainder >= trial)
        {
            remainder -= trial;
            root |= 1u;
        }
    }
    // One bit more is the sticky bit.
    return float_round_pack(0u, exponent / 2 - int(FLOAT_DIGITS / 2u) - 1,
                            (root << 1u) | (remainder != 0u ? 1u : 0u), why);
}

// --- Half floats, in integers ------------------------------------------------

// A half float's fields.
static const uint HALF_SIGN = 0x8000u;
static const uint HALF_FRACTION_BITS = 10u;
static const uint HALF_FRACTION = (1u << HALF_FRACTION_BITS) - 1u;
static const uint HALF_EXPONENT = 0x1fu;
static const uint HALF_INFINITY = HALF_EXPONENT << HALF_FRACTION_BITS;
// A NaN's quiet bit, the top of its fraction.
static const uint HALF_QUIET = 1u << (HALF_FRACTION_BITS - 1u);
// A single float's exponent field less a half float's, for one value.
static const uint HALF_TO_FLOAT_BIAS = 112u;
// The fraction bits a half float drops of a single float's.
static const uint HALF_DROPPED_BITS = FLOAT_FRACTION_BITS - HALF_FRACTION_BITS;
// What normalised shifts a subnormal half's fraction below.
static const uint HALF_NORMAL_LIMIT = 1u << (HALF_FRACTION_BITS + 1u);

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

// The single float of half float `raw`, exact: a subnormal one is
// normalised, and a NaN is quiet with its sign and payload
// (anaconda_wave::vector::widened). typed_channel refuses a NaN.
uint widened_half(uint raw)
{
    uint exponent = (raw >> HALF_FRACTION_BITS) & HALF_EXPONENT;
    uint fraction = raw & HALF_FRACTION;
    uint sign = (raw & HALF_SIGN) << 16u;
    uint2 n = normalised(fraction, HALF_NORMAL_LIMIT);
    bool subnormal = exponent == 0u;
    // A subnormal is a normal of exponent field 1 less the shift.
    uint field = subnormal ? 1u - n.y : exponent;
    uint kept = subnormal ? n.x & HALF_FRACTION : fraction;
    uint finite = ((field + HALF_TO_FLOAT_BIAS) << FLOAT_FRACTION_BITS) | (kept << HALF_DROPPED_BITS);
    uint special = FLOAT_INFINITY
        | (fraction == 0u ? 0u : (fraction | HALF_QUIET) << HALF_DROPPED_BITS);
    return sign | (exponent == HALF_EXPONENT ? special
        : subnormal && fraction == 0u ? 0u : finite);
}

// The half float of single float `bits`, rounded toward zero or to nearest
// even (anaconda_wave::vector::half_rounded, where its cases are said).
uint half_rounded(uint bits, bool toward_zero)
{
    uint exponent = float_exponent(bits);
    uint fraction = bits & FLOAT_FRACTION;
    // The exponent field of the smallest normal half.
    uint normal = HALF_TO_FLOAT_BIAS + 1u;
    uint under = exponent < normal ? normal - exponent : 0u;
    // Two bits past the significand leave less than half a unit.
    uint shift = min(HALF_DROPPED_BITS + under, FLOAT_FRACTION_BITS + 2u);
    uint significand = FLOAT_MIN_NORMAL | fraction;
    uint kept = significand >> shift;
    uint tie = 1u << (shift - 1u);
    uint rest = significand & (2u * tie - 1u);
    bool up = !toward_zero && (rest > tie || (rest == tie && (kept & 1u) != 0u));
    uint field = (exponent > normal ? exponent - normal : 0u) << HALF_FRACTION_BITS;
    uint magnitude = exponent == FLOAT_EXPONENT_MAX
            ? HALF_INFINITY | (fraction == 0u ? 0u : HALF_QUIET | (fraction >> HALF_DROPPED_BITS))
        : exponent >= HALF_TO_FLOAT_BIAS + HALF_EXPONENT ? HALF_INFINITY - (toward_zero ? 1u : 0u)
        : exponent == 0u ? 0u
        : field + kept + (up ? 1u : 0u);
    return ((bits >> 16u) & HALF_SIGN) | magnitude;
}

// --- The power of two and the base-two logarithm ---------------------------
//
// anaconda_wave::float::power step for step, in integers, so the bits are
// the interpreter's: a table and a short series, then one rounding. The
// writer puts its tables (FLOAT_LOG_OFFSETS ...) above this text.

// Fraction bits below the logarithm's table index, and the bits of its
// reciprocals: 1.0 is 2^15.
static const uint FLOAT_LOG_INDEX_SHIFT = 17u;
static const uint FLOAT_LOG_RECIPROCAL_ROUNDING = 1u << 22u;
// The logarithm's steps of 1/64.
static const uint FLOAT_LOG_STEPS_OVER_ONE = 64u;
// 1.0 as a significand times a reciprocal, 2^38: its high dword.
static const uint FLOAT_LOG_REDUCED_ONE_HIGH = 1u << 6u;
// The series' term is a product's bits from 38 up: the high dword's from 6.
static const uint FLOAT_LOG_TERM_SHIFT = 6u;
// A product of r and the series, 2^-69 a unit, to the sum's 2^-54.
static const uint FLOAT_LOG_PRODUCT_SHIFT = 15u;
// The sum's unit, 2^-54, and where an exponent's units start in its high
// dword: 54 - 32.
static const uint FLOAT_LOG_SUM_BITS = 54u;
static const uint FLOAT_LOG_EXPONENT_SHIFT = 22u;
// The power's fraction: 1.0 is 2^32; its table index is the top 6 bits.
static const uint FLOAT_EXP_INDEX_SHIFT = 26u;
static const uint FLOAT_EXP_REST = (1u << 26u) - 1u;
// The exponent field the significand is moved to bit 32 from: 150 - 32.
static const uint FLOAT_EXP_UNIT_FIELD = 118u;
// 1.0 as the series' 2^-31 units, and the product's unit: 2^-62.
static const uint FLOAT_EXP_SERIES_ONE = 1u << 31u;
static const uint FLOAT_EXP_PRODUCT_BITS = 62u;
// The bits of 128.0, from which the power is infinite, and of -126.0's
// magnitude, from which it is at or below the smallest normal.
static const uint FLOAT_EXP_OVERFLOW = 0x43000000u;
static const uint FLOAT_EXP_UNDERFLOW = 0x42fc0000u;

// The float nearest `sign` and `magnitude` * 2^`scale`, ties to even: the
// magnitude, not zero, cut to 32 bits with its lower bits as one sticky
// bit, then rounded once.
uint float_pack_64(uint sign, uint2 magnitude, int scale, out uint why)
{
    uint significand = magnitude.x;
    if (magnitude.y != 0u)
    {
        uint zeros = leading_zeros(magnitude.y);
        uint2 top = shift_left_64(magnitude, zeros);
        significand = top.y | (top.x != 0u ? 1u : 0u);
        scale += 32 - int(zeros);
    }
    return float_round_pack(sign, scale, significand, why);
}

// One step of Horner's rule for log2(1 + r) / r: the coefficient, less
// r times the series, or plus it below 1.
uint float_log_term(uint r, uint series, uint coefficient, bool below_one)
{
    uint term = multiply_32(r, series).y >> FLOAT_LOG_TERM_SHIFT;
    return below_one ? coefficient + term : coefficient - term;
}

uint float_log(uint a, out uint why)
{
    why = float_admit(a, 0u, 0u);
    uint result = 0u;
    if (why != 0u)
    {
    }
    else if (float_is_zero(a))
    {
        result = FLOAT_SIGN | FLOAT_INFINITY;
    }
    else if ((a & FLOAT_SIGN) != 0u)
    {
        why = FLOAT_NAN;
    }
    else if (a == FLOAT_INFINITY)
    {
        result = a;
    }
    else
    {
        int exponent = int(float_exponent(a)) - int(FLOAT_BIAS);
        uint fraction = a & FLOAT_FRACTION;
        uint step = (fraction + (1u << (FLOAT_LOG_INDEX_SHIFT - 1u))) >> FLOAT_LOG_INDEX_SHIFT;
        uint reciprocal = (FLOAT_LOG_RECIPROCAL_ROUNDING / (FLOAT_LOG_STEPS_OVER_ONE + step) + 1u) / 2u;
        // r = significand * reciprocal - 1, under 2^32 units in magnitude.
        uint2 reduced = subtract_64(multiply_32(float_significand(a), reciprocal),
                                    uint2(0u, FLOAT_LOG_REDUCED_ONE_HIGH));
        bool below_one = (reduced.y & FLOAT_SIGN) != 0u;
        uint r = below_one ? 0u - reduced.x : reduced.x;
        uint series = FLOAT_LOG_SERIES[5];
        series = float_log_term(r, series, FLOAT_LOG_SERIES[4], below_one);
        series = float_log_term(r, series, FLOAT_LOG_SERIES[3], below_one);
        series = float_log_term(r, series, FLOAT_LOG_SERIES[2], below_one);
        series = float_log_term(r, series, FLOAT_LOG_SERIES[1], below_one);
        series = float_log_term(r, series, FLOAT_LOG_SERIES[0], below_one);
        uint2 fraction_part = shift_right_64(multiply_32(r, series), FLOAT_LOG_PRODUCT_SHIFT);
        uint2 sum = add_64(uint2(0u, uint(exponent) << FLOAT_LOG_EXPONENT_SHIFT),
                           FLOAT_LOG_OFFSETS[step]);
        sum = below_one ? subtract_64(sum, fraction_part) : add_64(sum, fraction_part);
        bool negative = (sum.y & FLOAT_SIGN) != 0u;
        uint2 magnitude = negative ? subtract_64(uint2(0u, 0u), sum) : sum;
        // Only log2(1) is 0.
        if (nonzero(magnitude))
        {
            result = float_pack_64(negative ? FLOAT_SIGN : 0u, magnitude,
                                   -int(FLOAT_LOG_SUM_BITS), why);
        }
    }
    return result;
}

uint float_exp(uint a, out uint why)
{
    why = float_admit(a, 0u, 0u);
    uint magnitude = float_magnitude(a);
    bool negative = (a & FLOAT_SIGN) != 0u;
    uint result = 0u;
    if (why != 0u)
    {
    }
    else if (magnitude == 0u)
    {
        result = FLOAT_ONE;
    }
    else if (negative && magnitude == FLOAT_INFINITY)
    {
        result = 0u;
    }
    else if (!negative && magnitude >= FLOAT_EXP_OVERFLOW)
    {
        result = FLOAT_INFINITY;
    }
    else if (negative && magnitude >= FLOAT_EXP_UNDERFLOW)
    {
        why = FLOAT_DENORMAL;
    }
    else
    {
        // The value in units of 2^-32, toward zero.
        int shift = int(float_exponent(a)) - int(FLOAT_EXP_UNIT_FIELD);
        uint2 units = uint2(float_significand(a), 0u);
        if (shift >= 0)
        {
            units = shift_left_64(units, uint(shift));
        }
        else
        {
            units = shift_right_64(units, uint(min(-shift, 63)));
        }
        if (negative)
        {
            units = subtract_64(uint2(0u, 0u), units);
        }
        // Its floor, and 2^d for the fraction d past the table's step.
        int whole = int(units.y);
        uint step = units.x >> FLOAT_EXP_INDEX_SHIFT;
        uint d = units.x & FLOAT_EXP_REST;
        uint series = FLOAT_EXP_SERIES[3];
        series = FLOAT_EXP_SERIES[2] + multiply_32(d, series).y;
        series = FLOAT_EXP_SERIES[1] + multiply_32(d, series).y;
        series = FLOAT_EXP_SERIES[0] + multiply_32(d, series).y;
        uint power = FLOAT_EXP_SERIES_ONE + multiply_32(d, series).y;
        result = float_pack_64(0u, multiply_32(FLOAT_EXP_OFFSETS[step], power),
                               whole - int(FLOAT_EXP_PRODUCT_BITS), why);
    }
    return result;
}

// --- The sine and the cosine of a value in turns ---------------------------
//
// anaconda_wave::float::turn step for step, in integers as the power is. The
// writer puts its constants (FLOAT_SINE_SERIES ...) above this text.

// The exponent field of 1/8, whose last fraction bit is 2^-26, and a turn, a
// quarter and an eighth of one in those units.
static const uint FLOAT_EIGHTH_FIELD = 124u;
static const uint FLOAT_TURN_BITS = 26u;
static const uint FLOAT_TURN_QUARTER_BITS = 24u;
static const uint FLOAT_TURN_EIGHTH = 1u << 23u;
// 64 times a square to units of 2^-31: right by this less twice its field.
static const uint FLOAT_TURN_SQUARE_SHIFT = 263u;
// 1.0 as a square is 2^31; a square times a series, 2^-63 a unit, to the
// slope's 2^-37.
static const uint FLOAT_TURN_SQUARE_BITS = 31u;
static const uint FLOAT_TURN_PRODUCT_BITS = 63u;
static const uint FLOAT_TURN_SLOPE_SHIFT = 26u;
static const uint FLOAT_TURN_SLOPE_BITS = 37u;

// One step of Horner's rule: the term, less the square times the series.
uint float_turn_term(uint square, uint series, uint term)
{
    return term - shift_right_64(multiply_32(square, series), FLOAT_TURN_SQUARE_BITS).x;
}

// The sine of `a` turns and `quarter` quarters.
uint float_turned(uint a, uint quarter, out uint why)
{
    why = float_admit(a, 0u, 0u);
    uint magnitude = float_magnitude(a);
    uint result = 0u;
    if (why != 0u)
    {
    }
    else if (magnitude == 0u)
    {
        result = quarter == 0u ? a : FLOAT_ONE;
    }
    else if (magnitude == FLOAT_INFINITY)
    {
        why = FLOAT_NAN;
    }
    else
    {
        // |a| less the nearest quarter turn, exact: at most an eighth.
        uint field = float_exponent(a);
        uint rest = float_significand(a);
        uint sign = a & FLOAT_SIGN;
        bool below = false;
        if (field >= FLOAT_EIGHTH_FIELD)
        {
            // Whole turns dropped; a shift past them would wrap at 32.
            uint shift = field - FLOAT_EIGHTH_FIELD;
            uint turn = shift < FLOAT_TURN_BITS
                ? (rest << shift) & ((1u << FLOAT_TURN_BITS) - 1u)
                : 0u;
            uint nearest = (turn + FLOAT_TURN_EIGHTH) >> FLOAT_TURN_QUARTER_BITS;
            uint centre = nearest << FLOAT_TURN_QUARTER_BITS;
            below = turn < centre;
            rest = below ? centre - turn : turn - centre;
            quarter += nearest;
            field = FLOAT_EIGHTH_FIELD;
        }
        uint square = shift_right_64(multiply_32(rest, rest),
                                     min(FLOAT_TURN_SQUARE_SHIFT - 2u * field, 63u)).x;
        bool odd = (quarter & 1u) != 0u;
        uint series = odd ? FLOAT_COSINE_SERIES[4] : FLOAT_SINE_SERIES[4];
        series = float_turn_term(square, series, odd ? FLOAT_COSINE_SERIES[3] : FLOAT_SINE_SERIES[3]);
        series = float_turn_term(square, series, odd ? FLOAT_COSINE_SERIES[2] : FLOAT_SINE_SERIES[2]);
        series = float_turn_term(square, series, odd ? FLOAT_COSINE_SERIES[1] : FLOAT_SINE_SERIES[1]);
        series = float_turn_term(square, series, odd ? FLOAT_COSINE_SERIES[0] : FLOAT_SINE_SERIES[0]);
        uint2 product = multiply_32(square, series);
        if ((quarter & 2u) != 0u)
        {
            sign ^= FLOAT_SIGN;
        }
        uint2 value;
        int scale;
        if (odd)
        {
            value = subtract_64(uint2(0u, 1u << 31u), product);
            scale = -int(FLOAT_TURN_PRODUCT_BITS);
        }
        else
        {
            if (below)
            {
                sign ^= FLOAT_SIGN;
            }
            // `rest` is under 2^24 and the slope under 2^40.
            uint2 slope = subtract_64(FLOAT_TWO_PI, shift_right_64(product, FLOAT_TURN_SLOPE_SHIFT));
            value = multiply_32(rest, slope.x);
            value.y += rest * slope.y;
            scale = int(field) - int(FLOAT_WHOLE + FLOAT_TURN_SLOPE_BITS);
        }
        // Only a whole number of half turns gives 0.
        if (nonzero(value))
        {
            result = float_pack_64(sign, value, scale, why);
        }
    }
    return result;
}

// Whether `a` has one of `relations` (FLOAT_LESS ...) to `b`. A NaN is
// unordered; a denormal is refused, but by the conditions that hold for
// no relation or for every one, which read nothing.
bool float_compare(uint relations, uint a, uint b, out uint why)
{
    why = 0u;
    if (relations == 0u || relations == FLOAT_ANY_RELATION) { return relations != 0u; }
    if (is_denormal(a) || is_denormal(b))
    {
        why = FLOAT_DENORMAL;
        return false;
    }
    uint relation = is_nan(a) || is_nan(b) ? FLOAT_UNORDERED
        : float_key(a) < float_key(b) ? FLOAT_LESS
        : float_key(a) == float_key(b) ? FLOAT_EQUAL
        : FLOAT_GREATER;
    return (relations & relation) != 0u;
}

static const uint FLOAT_QUIET = 0x00400000u;

// Whether `a` is of one of `classes`: signaling and quiet NaNs, then a
// negative infinity, normal, denormal and zero, and last the same four,
// positive, in reverse order (anaconda_wave::float, of_class).
bool float_class(uint a, uint classes, out uint why)
{
    why = 0u;
    uint magnitude = float_magnitude(a);
    bool negative = (a & FLOAT_SIGN) != 0u;
    uint zero = (classes >> (negative ? 5u : 6u)) & 1u;
    uint own = is_nan(a) ? ((a & FLOAT_QUIET) == 0u ? 0u : 1u)
        : magnitude == FLOAT_INFINITY ? (negative ? 2u : 9u)
        : magnitude >= FLOAT_MIN_NORMAL ? (negative ? 3u : 8u)
        : negative ? 5u : 6u;
    if (is_denormal(a) && ((classes >> (negative ? 4u : 7u)) & 1u) != zero)
    {
        why = FLOAT_DENORMAL;
        return false;
    }
    return ((classes >> own) & 1u) != 0u;
}

// --- The single-float opcodes, one lane: D from up to three values ----------

uint v_add_f32(uint a, uint b, uint c, out uint why) { return float_add(a, b, why); }
uint v_sub_f32(uint a, uint b, uint c, out uint why) { return float_add(a, b ^ FLOAT_SIGN, why); }
uint v_subrev_f32(uint a, uint b, uint c, out uint why) { return float_add(b, a ^ FLOAT_SIGN, why); }
uint v_mul_f32(uint a, uint b, uint c, out uint why) { return float_mul(a, b, why); }
// A zero times anything is +0 (anaconda_wave::float, legacy_multiply).
uint v_mul_legacy_f32(uint a, uint b, uint c, out uint why)
{
    why = 0u;
    if (float_is_zero(a) || float_is_zero(b)) { return 0u; }
    return float_mul(a, b, why);
}
uint v_fma_f32(uint a, uint b, uint c, out uint why) { return float_fma(a, b, c, why); }
// So is a zero times anything here, before the sum (legacy_fused).
uint v_fma_legacy_f32(uint a, uint b, uint c, out uint why)
{
    bool zero = float_is_zero(a) || float_is_zero(b);
    return float_fma(zero ? 0u : a, zero ? 0u : b, c, why);
}
uint v_fmac_f32(uint a, uint b, uint c, out uint why) { return float_fma(a, b, c, why); }

uint v_min_f32(uint a, uint b, uint c, out uint why)
{
    why = float_ordered(a, b, c, false);
    return float_lesser(a, b);
}

uint v_max_f32(uint a, uint b, uint c, out uint why)
{
    why = float_ordered(a, b, c, false);
    return float_greater(a, b);
}

uint v_min3_f32(uint a, uint b, uint c, out uint why)
{
    why = float_ordered(a, b, c, true);
    return float_lesser(float_lesser(a, b), c);
}

uint v_max3_f32(uint a, uint b, uint c, out uint why)
{
    why = float_ordered(a, b, c, true);
    return float_greater(float_greater(a, b), c);
}

uint v_med3_f32(uint a, uint b, uint c, out uint why)
{
    why = float_ordered(a, b, c, true);
    return float_greater(float_lesser(a, b), float_lesser(float_greater(a, b), c));
}

uint v_trunc_f32(uint a, uint b, uint c, out uint why) { return float_whole(a, ROUND_TOWARD_ZERO, why); }
uint v_floor_f32(uint a, uint b, uint c, out uint why) { return float_whole(a, ROUND_DOWN, why); }
uint v_ceil_f32(uint a, uint b, uint c, out uint why) { return float_whole(a, ROUND_UP, why); }
uint v_rndne_f32(uint a, uint b, uint c, out uint why) { return float_whole(a, ROUND_NEAREST_EVEN, why); }
uint v_fract_f32(uint a, uint b, uint c, out uint why) { return float_fraction(a, why); }

uint v_cvt_f32_i32(uint a, uint b, uint c, out uint why)
{
    uint sign = a & FLOAT_SIGN;
    return float_of_integer(sign, sign != 0u ? 0u - a : a, why);
}

uint v_cvt_f32_u32(uint a, uint b, uint c, out uint why) { return float_of_integer(0u, a, why); }

static const uint BYTE_BITS = 8u;
static const uint BYTE = (1u << BYTE_BITS) - 1u;

// Byte `index` of `a`, from the low byte, as a float: a whole number up to
// 255, which no rounding changes.
uint float_of_byte(uint a, uint index, out uint why)
{
    return float_of_integer(0u, (a >> (index * BYTE_BITS)) & BYTE, why);
}

uint v_cvt_f32_ubyte0(uint a, uint b, uint c, out uint why) { return float_of_byte(a, 0u, why); }
uint v_cvt_f32_ubyte1(uint a, uint b, uint c, out uint why) { return float_of_byte(a, 1u, why); }
uint v_cvt_f32_ubyte2(uint a, uint b, uint c, out uint why) { return float_of_byte(a, 2u, why); }
uint v_cvt_f32_ubyte3(uint a, uint b, uint c, out uint why) { return float_of_byte(a, 3u, why); }
uint v_cvt_i32_f32(uint a, uint b, uint c, out uint why) { return float_to_integer(a, true, why); }
uint v_cvt_u32_f32(uint a, uint b, uint c, out uint why) { return float_to_integer(a, false, why); }

// Byte b[1:0] of `c` replaced by `a`, toward zero and held to 0 to 255
// (anaconda_wave::float, packed_byte).
uint v_cvt_pk_u8_f32(uint a, uint b, uint c, out uint why)
{
    why = is_nan(a) ? FLOAT_NAN : 0u;
    uint exponent = a >> FLOAT_FRACTION_BITS;
    // Of 2^0 to under 2^8: a negative one's exponent is over every other.
    uint whole = exponent < FLOAT_BIAS || (a & FLOAT_SIGN) != 0u ? 0u
        : exponent >= FLOAT_BIAS + BYTE_BITS ? BYTE
        : float_significand(a) >> (FLOAT_WHOLE - exponent);
    uint shift = (b & 3u) * BYTE_BITS;
    return (c & ~(BYTE << shift)) | (whole << shift);
}

// The axis a cube map's face is across, of a direction a, b, c without a
// NaN or a denormal: the one furthest from 0, the last of those equal
// (anaconda_wave::float, major_axis).
uint cube_axis(uint a, uint b, uint c)
{
    uint x = float_magnitude(a);
    uint y = float_magnitude(b);
    uint z = float_magnitude(c);
    return z >= x && z >= y ? 2u : y >= x ? 1u : 0u;
}

bool float_is_below_zero(uint a) { return (a & FLOAT_SIGN) != 0u && !float_is_zero(a); }

uint v_cubeid_f32(uint a, uint b, uint c, out uint why)
{
    why = float_admit(a, b, c);
    uint axis = cube_axis(a, b, c);
    uint across = axis == 2u ? c : axis == 1u ? b : a;
    uint ignored;
    return float_of_integer(0u, 2u * axis + (float_is_below_zero(across) ? 1u : 0u), ignored);
}

uint v_cubesc_f32(uint a, uint b, uint c, out uint why)
{
    why = float_admit(a, b, c);
    uint axis = cube_axis(a, b, c);
    if (axis == 2u) { return float_is_below_zero(c) ? a ^ FLOAT_SIGN : a; }
    if (axis == 1u) { return a; }
    return float_is_below_zero(a) ? c : c ^ FLOAT_SIGN;
}

uint v_cubetc_f32(uint a, uint b, uint c, out uint why)
{
    why = float_admit(a, b, c);
    if (cube_axis(a, b, c) != 1u) { return b ^ FLOAT_SIGN; }
    return float_is_below_zero(b) ? c ^ FLOAT_SIGN : c;
}

uint v_cubema_f32(uint a, uint b, uint c, out uint why)
{
    why = float_admit(a, b, c);
    uint axis = cube_axis(a, b, c);
    // Twice: the next exponent, an infinity's the same, a zero's none.
    uint across = axis == 2u ? c : axis == 1u ? b : a;
    uint magnitude = float_magnitude(across);
    if (magnitude != 0u && magnitude < FLOAT_INFINITY)
    {
        magnitude = min(magnitude + FLOAT_MIN_NORMAL, FLOAT_INFINITY);
    }
    return (across & FLOAT_SIGN) | magnitude;
}

uint v_rcp_f32(uint a, uint b, uint c, out uint why) { return float_rcp(a, why); }
uint v_rcp_iflag_f32(uint a, uint b, uint c, out uint why) { return float_rcp(a, why); }
uint v_sqrt_f32(uint a, uint b, uint c, out uint why) { return float_sqrt(a, why); }

// The reciprocal of the rounded root: two roundings, as the interpreter's.
uint v_rsq_f32(uint a, uint b, uint c, out uint why)
{
    uint root = float_sqrt(a, why);
    if (why != 0u) { return 0u; }
    return float_rcp(root, why);
}

uint v_exp_f32(uint a, uint b, uint c, out uint why) { return float_exp(a, why); }
uint v_log_f32(uint a, uint b, uint c, out uint why) { return float_log(a, why); }
uint v_sin_f32(uint a, uint b, uint c, out uint why) { return float_turned(a, 0u, why); }
// The cosine is the sine a quarter further, of either sign.
uint v_cos_f32(uint a, uint b, uint c, out uint why) { return float_turned(float_magnitude(a), 1u, why); }

// --- The half-float opcodes no single-float one gives, of widened values ----
//
// anaconda_wave::half::OPS. half_rounded then rounds what each gives: a sum
// comes to it rounded to odd, so that it is rounded once.

uint v_add_f16(uint a, uint b, uint c, out uint why) { return float_sum(a, b, true, why); }
uint v_sub_f16(uint a, uint b, uint c, out uint why) { return float_sum(a, b ^ FLOAT_SIGN, true, why); }
uint v_fma_f16(uint a, uint b, uint c, out uint why) { return float_fused(a, b, c, true, why); }
// 64.0: two to its power is past every half float, and to its opposite's.
static const uint HALF_MOST_POWER = 0x42800000u;
uint v_exp_f16(uint a, uint b, uint c, out uint why)
{
    uint magnitude = float_magnitude(a);
    bool past = magnitude > HALF_MOST_POWER && magnitude < FLOAT_INFINITY;
    return float_exp(past ? (a & FLOAT_SIGN) | HALF_MOST_POWER : a, why);
}
