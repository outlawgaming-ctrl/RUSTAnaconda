
// The typed loads' helpers, and the typed stores' (store.hlsl) besides,
// added after the prelude to a program the first time one of its
// instructions is either. The prelude has no host float; these have it
// where it is exact.

// A typed format's facts (emit.rs, `typed_facts`; TYPED_FACTS by number): 0
// when the format is not read, else the log2 of its channel bytes, or of a
// packed element's 4, in bits 1:0, its channels in TYPED_CHANNELS_SHIFT, its
// number (TYPED_UNORM ...) in TYPED_NUMBER_SHIFT, and the bits of each
// channel, 0 past the last, in TYPED_BITS_SHIFT.
static const uint TYPED_FIELD_MASK = 7u;

// Bytes of a channel of typed format `facts`, or of a packed element.
uint typed_channel_bytes(uint facts)
{
    return 1u << (facts & TYPED_SIZE_LOG);
}

// Channels of an element of typed format `facts`.
uint typed_channels(uint facts)
{
    return (facts >> TYPED_CHANNELS_SHIFT) & TYPED_FIELD_MASK;
}

// How typed format `facts` makes its channels dwords: TYPED_UNORM ...
uint typed_number(uint facts)
{
    return (facts >> TYPED_NUMBER_SHIFT) & TYPED_FIELD_MASK;
}

// The bits of each channel of typed format `facts`.
uint4 typed_bits(uint facts)
{
    return (facts >> (TYPED_BITS_SHIFT + TYPED_BITS_WIDTH * uint4(0u, 1u, 2u, 3u))) & ((1u << TYPED_BITS_WIDTH) - 1u);
}

// Whether an element of `bits`, typed_bits of `facts`, is one dword of
// several channels.
bool is_packed(uint facts, uint4 bits)
{
    return typed_channel_bytes(facts) == 4u && bits.x != 32u;
}

// Where each of the channels of `bits` bits starts in a packed dword.
uint4 field_shifts(uint4 bits)
{
    return uint4(0u, bits.x, bits.x + bits.y, bits.x + bits.y + bits.z);
}

// Whether channel select `select` gives a dword of format `facts`: 0, 1
// or one of its channels (anaconda_wave::memory::Typed::check_selects).
bool select_fits(uint select, uint facts)
{
    return select == SELECT_ZERO || select == SELECT_ONE
        || (select >= SELECT_X && select - SELECT_X < typed_channels(facts));
}

// `yes` where `which`, else `no`: HLSL 2021 has no choice by a vector.
uint4 either(bool4 which, uint4 yes, uint4 no)
{
    return uint4(which.x ? yes.x : no.x, which.y ? yes.y : no.y, which.z ? yes.z : no.z, which.w ? yes.w : no.w);
}

// The dwords the `bits` bits `raw` of each channel (2, 8, 10, 11, 16 or 32 of
// them, or 0 of a channel the format lacks) give as `number`, a float's NaN a
// NaN (anaconda_wave::memory::Typed::channel). The four are made at once, as
// FXC takes one operation on a vector for about as long as one on a number.
uint4 field_channels(uint4 raw, uint4 bits, uint number)
{
    bool is_float = number == TYPED_FLOAT;
    bool norm = number == TYPED_UNORM || number == TYPED_SNORM;
    bool is_signed = number == TYPED_SINT || number == TYPED_SNORM || number == TYPED_SSCALED;
    uint4 sign = 1u << (bits - 1u);
    uint4 whole = is_signed ? (raw ^ sign) - sign : raw;
    // A float of 11 or 10 bits is a half float less its sign and last bits.
    // A half float is its significand times 2^(exponent - 25), a subnormal
    // one's exponent 1; an infinity's or a NaN's is moved to a single's.
    uint4 half_float = raw << (15u - min(bits, 15u));
    uint4 exponent = (half_float >> HALF_FRACTION_BITS) & HALF_EXPONENT;
    uint4 significand = (half_float & HALF_FRACTION) | either(exponent == 0u, 0u, HALF_FRACTION + 1u);
    uint4 half_place = 25u - max(exponent, 1u) - either(exponent == HALF_EXPONENT, HALF_TO_FLOAT_BIAS, 0u);
    uint4 magnitude = is_float ? significand : asuint(abs(asint(whole)));
    // At most 16 bits, which a single float holds.
    uint4 single = asuint(float4(magnitude));
    uint4 width = number == TYPED_SNORM ? bits - 1u : bits;
    uint4 made = single - ((is_float ? half_place : norm ? width : 0u) << FLOAT_FRACTION_BITS);
    // c / (2^width - 1) has the `width` digits of c repeated, so that no tie
    // is possible: it rounds up exactly when the digit after the 24 kept is 1.
    // The first of `digits` is a 1, and those repeated are 28 or more.
    uint4 digits = FLOAT_SIGN | (single << 8u);
    uint4 repeated = digits | (digits >> width);
    repeated |= repeated >> (2u * width);
    repeated = either(width == 2u, (digits >> 30u) * 0x55555555u, repeated);
    uint4 quotient = made + ((repeated - digits + 0x80u) >> 8u);
    made = norm ? either(magnitude >= (1u << width) - 1u, FLOAT_ONE, quotient) : made;
    made = either(magnitude == 0u, 0u, made) | ((is_float ? raw << 16u : whole) & FLOAT_SIGN);
    return number == TYPED_UINT || number == TYPED_SINT || bits.x == 32u ? whole : made;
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
    uint stride = (ld(first + 1u) >> STRIDE_SHIFT) & STRIDE_BITS;
    uint records = ld(first + 2u);
    uint mode = (ld(first + 3u) & OOB_SELECT_BITS) >> OOB_SELECT_SHIFT;
    bool past_bytes = offset.y != 0u || offset.x > records || records - offset.x < bytes;
    bool out_of_range = mode == OOB_SELECT_RAW ? past_bytes
        : index >= records || (mode == OOB_SELECT_WITH_OFFSET && (offset.y != 0u || offset.x >= stride));
    // In range by OOB_SELECT 0, the offset is below the stride.
    bool straddles = mode == OOB_SELECT_RAW ? out_of_range && offset.y == 0u && offset.x < records
        : mode == OOB_SELECT_WITH_OFFSET && !out_of_range && offset.x + bytes > stride;
    uint4 raw = typed_base(first);
    bool holds = buffer_holds(raw, offset, bytes);
    // An access without an index names record 0.
    uint2 at = add_pair(times_stride(index, stride), offset.x) + uint2(0u, offset.y);
    uint range = !indexed ? (holds ? RANGE_IN : RANGE_NOT_GIVEN)
        : straddles ? RANGE_STRADDLES : out_of_range ? RANGE_OUT : RANGE_IN;
    return uint3(byte_address(raw.xy, at), range);
}

// The first TYPED_ code that refuses the element typed_at put at `element`,
// of channels of `size` bytes, or 0: `past` where it is out of range.
uint element_refused(uint3 element, uint size, uint past)
{
    return element.z == RANGE_OUT ? past
        : element.z == RANGE_STRADDLES ? TYPED_STRADDLES
        : element.z == RANGE_NOT_GIVEN ? TYPED_NOT_GIVEN
        : (element.x & (size - 1u)) != 0u ? TYPED_UNALIGNED
        : 0u;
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
    uint number = typed_number(facts);
    uint4 bits = typed_bits(facts);
    bool packed = is_packed(facts, bits);
    uint size = typed_channel_bytes(facts);
    uint count = packed ? 1u : typed_channels(facts);
    uint3 element = typed_at(first, size * count, indexed, index, offset);
    uint code = element_refused(element, size, selects_one ? TYPED_SELECTS_ONE : 0u);
    bool reading = code == 0u && element.z == RANGE_IN;
    uint4 raw = 0u;
    // Each channel's bits are moved in from w, not named by `c`: FXC unrolls
    // a loop that indexes a vector, and compiles its body four times.
    [loop] for (uint c = 0u; c < 4u; c++)
    {
        uint read = 0u;
        if (reading && code == 0u && c < count)
        {
            uint2 at = add_pair(element.xy, c * size);
            uint2 loaded = mem_dword(uint2(at.x & ~3u, at.y));
            // To its byte by constant shifts: WARP has read wrong bits by a
            // computed one (permuted_byte, prelude).
            read = (at.x & 2u) != 0u ? loaded.x >> 16u : loaded.x;
            read = ((at.x & 1u) != 0u ? read >> 8u : read) & (0xffffffffu >> (32u - 8u * size));
            code = loaded.y == 0u ? TYPED_NOT_GIVEN : 0u;
        }
        raw = uint4(raw.yzw, read);
    }
    raw = packed ? (raw.x >> field_shifts(bits)) & ((1u << bits) - 1u) : raw;
    uint4 channels = field_channels(raw, bits, number);
    uint one = number == TYPED_UINT || number == TYPED_SINT ? 1u : FLOAT_ONE;
    uint4 from = selects & 3u;
    uint4 chosen = uint4(channels[from.x], channels[from.y], channels[from.z], channels[from.w]);
    result = either(selects == SELECT_ZERO, 0u, either(selects == SELECT_ONE, one, chosen));
    // A channel is read only after those before it, so its NaN comes before
    // the code of a later one.
    bool4 nan = (channels & ~FLOAT_SIGN) > FLOAT_INFINITY;
    return number == TYPED_FLOAT && bits.x != 32u && any(nan) ? TYPED_HALF_NAN : code;
}
