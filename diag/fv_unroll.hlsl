static const uint LANES = 64u;
static const uint HELD = 1u;
static const uint LAUNCHED_LOW = 1u;
static const uint LAUNCHED_HIGH = 0u;
static const uint HALF_LANES = 32u;
static const uint QUAD_LANES = 4u;
static const uint ROW_LANES = 16u;
static const uint BANK_LANES = 4u;
static const uint DPP8_LANES = 8u;
static const uint PERMLANE_SELECT_BITS = 4u;
static const uint PERMUTE_LANE_BYTES = 4u;
static const uint NOT_FOUND = 4294967295u;
static const uint NO_LANE = 4294967295u;
static const uint VCC = 106u;
static const uint EXEC = 108u;
static const uint SCC = 111u;
static const uint STATUS = 112u;
static const uint AT = 113u;
static const uint STEPS = 114u;
static const uint LAUNCH_REGION = 117u;
static const uint WAVE_DWORDS = 128u;
static const uint STEP_LIMIT = 100u;
static const uint ENDED = 0u;
static const uint STEP_LIMITED = 4294967294u;
static const uint RUNNING = 4294967293u;
static const uint NO_CASE = 4294967292u;
static const uint STRIDE_SHIFT = 16u;
static const uint STRIDE_ONE = 1u;
static const uint NO_BOUND = 4294967295u;
static const uint RAW_DWORDS = 285298604u;
static const uint BASE_HIGH = 65535u;
static const uint FIELD_OFFSET = 31u;
static const uint FIELD_WIDTH_SHIFT = 16u;
static const uint FIELD_WIDTH_BITS = 127u;
static const uint FLOAT_LESS = 1u;
static const uint FLOAT_EQUAL = 2u;
static const uint FLOAT_GREATER = 4u;
static const uint FLOAT_UNORDERED = 8u;
static const uint FLOAT_ANY_RELATION = 15u;
static const uint FLOAT_NAN = 1u;
static const uint FLOAT_DENORMAL = 2u;
static const uint FLOAT_SIGNED_ZERO = 3u;
static const uint FLOAT_FRACT_ONE = 4u;
static const uint FLOAT_OUT_OF_RANGE = 5u;
static const uint LAUNCH_DWORDS = 117u;
static const uint EXPORT_WRITTEN = 1u;
static const uint EXPORT_ENABLE_SHIFT = 1u;
static const uint EXPORT_COMPR = 32u;
static const uint EXPORT_VM = 128u;
static const uint EXPORT_LANES_AT = 1u;
static const uint EXPORT_VALUES_AT = 3u;
static const uint FORMAT_R32 = 1u;
static const uint FORMAT_GR32 = 2u;
static const uint FORMAT_AR32 = 3u;
static const uint FORMAT_ABGR32 = 9u;
static const uint FORMAT_FP16_ABGR = 4u;
static const uint STOP_STEP_LIMIT = 0u;
static const uint STOP_NO_MEANING = 1u;
static const uint STOP_FIRST_REASON = 2u;

// The wave of this invocation.
static uint state[WAVE_DWORDS];
// A count for each reason a lane stops (see DrawStop::slot).
RWStructuredBuffer<uint> stops : register(u0);

uint ld(uint index)
{
    return state[index];
}

void st(uint index, uint value)
{
    state[index] = value;
}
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
//
// The dwords of the one memory region every wave is given, raw (see
// state.rs, memory_image): a buffer placed over title memory can be bound.
StructuredBuffer<uint> memory : register(t0);
// The launch block (see state.rs, Layout::launch): the scalar head a draw
// launches its wave with, then the tail, which starts with the region's
// header at LAUNCH_REGION: its base address as a pair, its dwords' count.
StructuredBuffer<uint> launch : register(t1);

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

bool nonzero(uint2 value)
{
    return (value.x | value.y) != 0u;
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

// The base address of the buffer descriptor at SGPR `first`, as a pair,
// with x of the result's third dword 1 when it is the one shape read.
uint3 descriptor_base(uint first)
{
    bool raw = ld(first + 1u) >> STRIDE_SHIFT == STRIDE_ONE
    && ld(first + 2u) == NO_BOUND && ld(first + 3u) == RAW_DWORDS;
    return uint3(ld(first), ld(first + 1u) & BASE_HIGH, raw ? 1u : 0u);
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

// The dword of the memory at `address`, with y 1 when it is given and
// dword-aligned, else 0 and 0. A uint2 address has no 64-bit arithmetic.
uint2 mem_dword(uint2 address)
{
    uint2 base = uint2(launch[LAUNCH_REGION], launch[LAUNCH_REGION + 1u]);
    uint low = address.x - base.x;
    uint high = address.y - base.y - (address.x < base.x ? 1u : 0u);
    uint index = low / 4u;
    bool given = high == 0u && (low & 3u) == 0u && index < launch[LAUNCH_REGION + 2u];
    // A root view has no bounds, and the compiler may run both sides of a
    // branch, so the read itself never leaves the region.
    uint value = memory[given ? index : 0u];
    return given ? uint2(value, 1u) : uint2(0u, 0u);
}

// Whether a lane is active that the wave was not launched with: one past
// the lanes the state holds (see emit.rs, `Emitter::instruction`).
bool outside_launched()
{
    uint2 exec = pair(EXEC);
    return (exec.x & ~LAUNCHED_LOW) != 0u || (exec.y & ~LAUNCHED_HIGH) != 0u;
}

// An export's source: each lane of `exec` the VGPR at `from`, and 0 in
// the others, into the lanes at `at`.
void export_lanes(uint at, uint from, uint2 exec)
{
    [unroll] for (uint lane = 0u; lane < HELD; lane++)
    {
        st(at + lane, lane_bit(exec, lane) ? ld(from + lane) : 0u);
    }
}

// Writes the lanes of `written` their results, into the VGPR at `first`.
void write_lanes(uint first, uint2 written)
{
    [unroll] for (uint lane = 0u; lane < HELD; lane++)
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
    [unroll] for (uint lane = 0u; lane < HELD; lane++)
    {
        if (lane_bit(exec, lane))
        {
            st(first + lane, lane_loaded[from + lane]);
        }
    }
}

void clear_received()
{
    [unroll] for (uint lane = 0u; lane < HELD; lane++)
    {
        lane_received[lane] = 0u;
    }
}

// Zero bits below the lowest set bit of a value that is not zero.
uint trailing_zeros(uint value)
{
    return countbits((value & (0u - value)) - 1u);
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

// 64-bit shifts by the low 6 bits of `amount`, as the hardware reads them.
uint2 shift_left_64(uint2 value, uint amount)
{
    amount &= 63u;
    if (amount == 0u) { return value; }
    if (amount < 32u)
    {
        return uint2(value.x << amount, (value.y << amount) | (value.x >> (32u - amount)));
    }
    return uint2(0u, value.x << (amount - 32u));
}

uint2 shift_right_64(uint2 value, uint amount)
{
    amount &= 63u;
    if (amount == 0u) { return value; }
    if (amount < 32u)
    {
        return uint2((value.x >> amount) | (value.y << (32u - amount)), value.y >> amount);
    }
    return uint2(value.y >> (amount - 32u), 0u);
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
// finite value past the largest half float gives the largest. Not for a
// NaN, nor a value not zero below the smallest normal half float.
uint half_toward_zero(uint bits)
{
    uint sign = (bits >> 16u) & 0x8000u;
    uint exponent = (bits >> 23u) & 0xffu;
    uint fraction = bits & 0x7fffffu;
    uint normal = ((exponent - 112u) << 10u) | (fraction >> 13u);
    // Below 2^-14 only a zero is left.
    uint magnitude = exponent == 0xffu ? 0x7c00u
    : exponent >= 143u ? 0x7bffu
    : exponent > 112u ? normal
    : 0u;
    return sign | magnitude;
}

bool is_nan(uint bits) { return (bits & 0x7fffffffu) > 0x7f800000u; }

// Whether single float `bits` is not zero and below 2^-14, the smallest
// normal half float: what it packs to is the float mode's denormal field.
bool below_normal_half(uint bits)
{
    uint magnitude = bits & 0x7fffffffu;
    return magnitude != 0u && magnitude < 0x38800000u;
}

// Which half float a NaN packs to is not established, nor what the
// denormal mode makes of a value below the smallest normal half.
bool v_cvt_pkrtz_f16_f32_refuses(uint a, uint b)
{
    return is_nan(a) || is_nan(b) || below_normal_half(a) || below_normal_half(b);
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
    if (amount == 0u) { return value; }
    if (amount >= 64u) { return uint2(nonzero(value) ? 1u : 0u, 0u); }
    uint2 shifted = shift_right_64(value, amount);
    uint2 back = shift_left_64(shifted, amount);
    bool lost = back.x != value.x || back.y != value.y;
    return uint2(shifted.x | (lost ? 1u : 0u), shifted.y);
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
uint float_round_pack(uint sign, int exponent, uint significand, out uint why)
{
    why = 0u;
    uint zeros = leading_zeros(significand);
    significand <<= zeros;
    // The leading one is bit 31: 24 bits are kept and the rest decide the
    // rounding.
    int field = exponent - int(zeros) + 31 + int(FLOAT_BIAS);
    uint kept = significand >> FLOAT_ROUND_BITS;
    uint rest = significand & (2u * FLOAT_ROUND_TIE - 1u);
    bool odd = (kept & 1u) != 0u;
    if (rest > FLOAT_ROUND_TIE || (rest == FLOAT_ROUND_TIE && odd)) { kept += 1u; }
    if (kept == 2u * FLOAT_MIN_NORMAL)
    {
        kept = FLOAT_MIN_NORMAL;
        field += 1;
    }
    if (field >= int(FLOAT_EXPONENT_MAX)) { return sign | FLOAT_INFINITY; }
    if (field < 1 || (field == 1 && kept == FLOAT_MIN_NORMAL))
    {
        why = FLOAT_DENORMAL;
        return 0u;
    }
    return sign | (uint(field) << FLOAT_FRACTION_BITS) | (kept & FLOAT_FRACTION);
}

// Bits a significand is moved up by before a sum, to keep what an
// alignment shifts out.
static const uint FLOAT_GUARD_BITS = 7u;

uint float_add(uint a, uint b, out uint why)
{
    why = float_admit(a, b, 0u);
    if (why != 0u) { return 0u; }
    if (float_is_infinite(a) || float_is_infinite(b))
    {
        if (float_is_infinite(a) && float_is_infinite(b) && a != b)
        {
            why = FLOAT_NAN;
            return 0u;
        }
        return float_is_infinite(a) ? a : b;
    }
    // A sum of zeros is -0 only when both are.
    if (float_is_zero(a) && float_is_zero(b)) { return a & b; }
    if (float_is_zero(a)) { return float_kept(b, why); }
    if (float_is_zero(b)) { return float_kept(a, why); }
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
    // An exact zero difference is +0.
    if (sum == 0u) { return 0u; }
    int exponent = int(float_exponent(a)) - int(FLOAT_WHOLE + FLOAT_GUARD_BITS);
    return float_round_pack(a & FLOAT_SIGN, exponent, sum, why);
}

// Bits of a 48-bit product below its top 32.
static const uint PRODUCT_LOW_BITS = 16u;

uint float_mul(uint a, uint b, out uint why)
{
    why = float_admit(a, b, 0u);
    if (why != 0u) { return 0u; }
    uint sign = (a ^ b) & FLOAT_SIGN;
    bool zero = float_is_zero(a) || float_is_zero(b);
    if (float_is_infinite(a) || float_is_infinite(b))
    {
        if (zero) { why = FLOAT_NAN; }
        return sign | FLOAT_INFINITY;
    }
    if (zero) { return sign; }
    uint2 product = multiply_32(float_significand(a), float_significand(b));
    // The top 32 of its 48 bits, the 16 below as the sticky bit.
    uint significand = shift_right_sticky_64(product, PRODUCT_LOW_BITS).x;
    int exponent = int(float_exponent(a)) + int(float_exponent(b))
    - int(2u * FLOAT_WHOLE - PRODUCT_LOW_BITS);
    return float_round_pack(sign, exponent, significand, why);
}

// Bits the product and the addend of a fused multiply-add are moved up by,
// to bit 62 of a 64-bit sum: the lower of the two is shifted down to the
// other, and only a value far below the other loses bits to the sticky
// bit.
static const uint FMA_PRODUCT_SHIFT = 15u;
static const uint FMA_ADDEND_SHIFT = 39u;

// a * b + c, rounded once.
uint float_fma(uint a, uint b, uint c, out uint why)
{
    why = float_admit(a, b, c);
    if (why != 0u) { return 0u; }
    uint product_sign = (a ^ b) & FLOAT_SIGN;
    uint addend_sign = c & FLOAT_SIGN;
    bool zero = float_is_zero(a) || float_is_zero(b);
    if (float_is_infinite(a) || float_is_infinite(b))
    {
        if (zero || (float_is_infinite(c) && addend_sign != product_sign)) { why = FLOAT_NAN; }
        return product_sign | FLOAT_INFINITY;
    }
    if (float_is_infinite(c)) { return c; }
    // A sum of zeros is -0 only when both are.
    if (zero && float_is_zero(c)) { return product_sign & addend_sign; }
    if (zero) { return float_kept(c, why); }
    uint2 sum = shift_left_64(multiply_32(float_significand(a), float_significand(b)),
    FMA_PRODUCT_SHIFT);
    int exponent = int(float_exponent(a)) + int(float_exponent(b))
    - int(2u * FLOAT_WHOLE + FMA_PRODUCT_SHIFT);
    uint sign = product_sign;
    if (!float_is_zero(c))
    {
        uint2 product = sum;
        // The significand moved up by FMA_ADDEND_SHIFT, 32 of it by place.
        uint2 addend = uint2(0u, float_significand(c) << (FMA_ADDEND_SHIFT - 32u));
        int addend_exponent = int(float_exponent(c)) - int(FLOAT_WHOLE + FMA_ADDEND_SHIFT);
        if (exponent > addend_exponent)
        {
            addend = shift_right_sticky_64(addend, uint(exponent - addend_exponent));
        }
        else
        {
            product = shift_right_sticky_64(product, uint(addend_exponent - exponent));
            exponent = addend_exponent;
        }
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
        // An exact zero difference is +0.
        if (!nonzero(sum)) { return 0u; }
    }
    if (sum.y == 0u) { return float_round_pack(sign, exponent, sum.x, why); }
    // The top 32 bits, the rest as the sticky bit.
    uint zeros = leading_zeros(sum.y);
    sum = shift_left_64(sum, zeros);
    return float_round_pack(sign, exponent + 32 - int(zeros),
    sum.y | (sum.x != 0u ? 1u : 0u), why);
}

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

// --- The single-float opcodes, one lane: D from up to three values ----------

uint v_add_f32(uint a, uint b, uint c, out uint why) { return float_add(a, b, why); }
uint v_sub_f32(uint a, uint b, uint c, out uint why) { return float_add(a, b ^ FLOAT_SIGN, why); }
uint v_subrev_f32(uint a, uint b, uint c, out uint why) { return float_add(b, a ^ FLOAT_SIGN, why); }
uint v_mul_f32(uint a, uint b, uint c, out uint why) { return float_mul(a, b, why); }
uint v_fma_f32(uint a, uint b, uint c, out uint why) { return float_fma(a, b, c, why); }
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
static const uint LAUNCH_BUFFER = 120u;
static const uint LAUNCH_BUFFER_STRIDE = 122u;
static const uint LAUNCH_BUFFER_VERTICES = 123u;
static const uint UNORM8[256] = { 0x0u, 0x3b808081u, 0x3c008081u, 0x3c40c0c1u, 0x3c808081u, 0x3ca0a0a1u, 0x3cc0c0c1u, 0x3ce0e0e1u, 0x3d008081u, 0x3d109091u, 0x3d20a0a1u, 0x3d30b0b1u, 0x3d40c0c1u, 0x3d50d0d1u, 0x3d60e0e1u, 0x3d70f0f1u, 0x3d808081u, 0x3d888889u, 0x3d909091u, 0x3d989899u, 0x3da0a0a1u, 0x3da8a8a9u, 0x3db0b0b1u, 0x3db8b8b9u, 0x3dc0c0c1u, 0x3dc8c8c9u, 0x3dd0d0d1u, 0x3dd8d8d9u, 0x3de0e0e1u, 0x3de8e8e9u, 0x3df0f0f1u, 0x3df8f8f9u, 0x3e008081u, 0x3e048485u, 0x3e088889u, 0x3e0c8c8du, 0x3e109091u, 0x3e149495u, 0x3e189899u, 0x3e1c9c9du, 0x3e20a0a1u, 0x3e24a4a5u, 0x3e28a8a9u, 0x3e2cacadu, 0x3e30b0b1u, 0x3e34b4b5u, 0x3e38b8b9u, 0x3e3cbcbdu, 0x3e40c0c1u, 0x3e44c4c5u, 0x3e48c8c9u, 0x3e4ccccdu, 0x3e50d0d1u, 0x3e54d4d5u, 0x3e58d8d9u, 0x3e5cdcddu, 0x3e60e0e1u, 0x3e64e4e5u, 0x3e68e8e9u, 0x3e6cecedu, 0x3e70f0f1u, 0x3e74f4f5u, 0x3e78f8f9u, 0x3e7cfcfdu, 0x3e808081u, 0x3e828283u, 0x3e848485u, 0x3e868687u, 0x3e888889u, 0x3e8a8a8bu, 0x3e8c8c8du, 0x3e8e8e8fu, 0x3e909091u, 0x3e929293u, 0x3e949495u, 0x3e969697u, 0x3e989899u, 0x3e9a9a9bu, 0x3e9c9c9du, 0x3e9e9e9fu, 0x3ea0a0a1u, 0x3ea2a2a3u, 0x3ea4a4a5u, 0x3ea6a6a7u, 0x3ea8a8a9u, 0x3eaaaaabu, 0x3eacacadu, 0x3eaeaeafu, 0x3eb0b0b1u, 0x3eb2b2b3u, 0x3eb4b4b5u, 0x3eb6b6b7u, 0x3eb8b8b9u, 0x3ebababbu, 0x3ebcbcbdu, 0x3ebebebfu, 0x3ec0c0c1u, 0x3ec2c2c3u, 0x3ec4c4c5u, 0x3ec6c6c7u, 0x3ec8c8c9u, 0x3ecacacbu, 0x3ecccccdu, 0x3ecececfu, 0x3ed0d0d1u, 0x3ed2d2d3u, 0x3ed4d4d5u, 0x3ed6d6d7u, 0x3ed8d8d9u, 0x3edadadbu, 0x3edcdcddu, 0x3edededfu, 0x3ee0e0e1u, 0x3ee2e2e3u, 0x3ee4e4e5u, 0x3ee6e6e7u, 0x3ee8e8e9u, 0x3eeaeaebu, 0x3eececedu, 0x3eeeeeefu, 0x3ef0f0f1u, 0x3ef2f2f3u, 0x3ef4f4f5u, 0x3ef6f6f7u, 0x3ef8f8f9u, 0x3efafafbu, 0x3efcfcfdu, 0x3efefeffu, 0x3f008081u, 0x3f018182u, 0x3f028283u, 0x3f038384u, 0x3f048485u, 0x3f058586u, 0x3f068687u, 0x3f078788u, 0x3f088889u, 0x3f09898au, 0x3f0a8a8bu, 0x3f0b8b8cu, 0x3f0c8c8du, 0x3f0d8d8eu, 0x3f0e8e8fu, 0x3f0f8f90u, 0x3f109091u, 0x3f119192u, 0x3f129293u, 0x3f139394u, 0x3f149495u, 0x3f159596u, 0x3f169697u, 0x3f179798u, 0x3f189899u, 0x3f19999au, 0x3f1a9a9bu, 0x3f1b9b9cu, 0x3f1c9c9du, 0x3f1d9d9eu, 0x3f1e9e9fu, 0x3f1f9fa0u, 0x3f20a0a1u, 0x3f21a1a2u, 0x3f22a2a3u, 0x3f23a3a4u, 0x3f24a4a5u, 0x3f25a5a6u, 0x3f26a6a7u, 0x3f27a7a8u, 0x3f28a8a9u, 0x3f29a9aau, 0x3f2aaaabu, 0x3f2babacu, 0x3f2cacadu, 0x3f2dadaeu, 0x3f2eaeafu, 0x3f2fafb0u, 0x3f30b0b1u, 0x3f31b1b2u, 0x3f32b2b3u, 0x3f33b3b4u, 0x3f34b4b5u, 0x3f35b5b6u, 0x3f36b6b7u, 0x3f37b7b8u, 0x3f38b8b9u, 0x3f39b9bau, 0x3f3ababbu, 0x3f3bbbbcu, 0x3f3cbcbdu, 0x3f3dbdbeu, 0x3f3ebebfu, 0x3f3fbfc0u, 0x3f40c0c1u, 0x3f41c1c2u, 0x3f42c2c3u, 0x3f43c3c4u, 0x3f44c4c5u, 0x3f45c5c6u, 0x3f46c6c7u, 0x3f47c7c8u, 0x3f48c8c9u, 0x3f49c9cau, 0x3f4acacbu, 0x3f4bcbccu, 0x3f4ccccdu, 0x3f4dcdceu, 0x3f4ececfu, 0x3f4fcfd0u, 0x3f50d0d1u, 0x3f51d1d2u, 0x3f52d2d3u, 0x3f53d3d4u, 0x3f54d4d5u, 0x3f55d5d6u, 0x3f56d6d7u, 0x3f57d7d8u, 0x3f58d8d9u, 0x3f59d9dau, 0x3f5adadbu, 0x3f5bdbdcu, 0x3f5cdcddu, 0x3f5ddddeu, 0x3f5ededfu, 0x3f5fdfe0u, 0x3f60e0e1u, 0x3f61e1e2u, 0x3f62e2e3u, 0x3f63e3e4u, 0x3f64e4e5u, 0x3f65e5e6u, 0x3f66e6e7u, 0x3f67e7e8u, 0x3f68e8e9u, 0x3f69e9eau, 0x3f6aeaebu, 0x3f6bebecu, 0x3f6cecedu, 0x3f6dedeeu, 0x3f6eeeefu, 0x3f6feff0u, 0x3f70f0f1u, 0x3f71f1f2u, 0x3f72f2f3u, 0x3f73f3f4u, 0x3f74f4f5u, 0x3f75f5f6u, 0x3f76f6f7u, 0x3f77f7f8u, 0x3f78f8f9u, 0x3f79f9fau, 0x3f7afafbu, 0x3f7bfbfcu, 0x3f7cfcfdu, 0x3f7dfdfeu, 0x3f7efeffu, 0x3f800000u };
static const uint FETCH_OFFSETS[6] = { 0u, 4u, 8u, 12u, 16u, 20u };
static const uint FETCH_AT[9] = { 0u, 4u, 8u, 12u, 12u, 12u, 12u, 16u, 20u };
static const uint FETCH_TO[9] = { 118u, 119u, 120u, 121u, 122u, 123u, 124u, 125u, 126u };
static const uint FETCH_SHIFT[9] = { 0u, 0u, 0u, 0u, 8u, 16u, 24u, 0u, 0u };
static const uint FETCH_KIND[9] = { 0u, 0u, 0u, 1u, 1u, 1u, 1u, 0u, 0u };

// The dword `bytes` past `base`, as mem_dword gives it: not given where
// the sum wraps past the top of the address space, as the interpreter's
// checked sums are not.
uint2 fetch_dword(uint2 base, uint bytes)
{
    uint2 address = add_pair(base, bytes);
    return address.y < base.y ? uint2(0u, 0u) : mem_dword(address);
}

uint2 at_0()
{
    uint go = 0u;
    uint stop = RUNNING;
    // s_swappc_b64 s[4:5], s[4:5]
    uint refused = 0u;
    uint2 exec = pair(EXEC);
    uint2 vertex_base = uint2(launch[LAUNCH_BUFFER], launch[LAUNCH_BUFFER + 1u]);
    uint stride = launch[LAUNCH_BUFFER_STRIDE];
    uint vertices = launch[LAUNCH_BUFFER_VERTICES];
    refused = outside_launched() ? 3u : 0u;
    {
        [unroll] for (uint lane = 0u; lane < HELD; lane++)
        {
            if (lane_bit(exec, lane))
            {
                if (refused == 0u)
                {
                    uint n = ld(117u + lane);
                    if (n >= vertices)
                    {
                        refused = 1u;
                    }
                    else
                    {
                        // Below vertices, size / stride: a vertex's bytes count in 32 bits.
                        uint at_vertex = n * stride;
                        [loop] for (uint d = 0u; d < 6u; d++)
                        {
                            if (fetch_dword(vertex_base, at_vertex + FETCH_OFFSETS[d]).y == 0u)
                            {
                                refused = 2u;
                            }
                        }
                    }
                }
            }
        }
    }
    if (refused == 1u)
    {
        stop = 1u;
    }
    else if (refused == 2u)
    {
        stop = 2u;
    }
    else if (refused == 3u)
    {
        stop = 3u;
    }
    else
    {
        {
            [unroll] for (uint lane = 0u; lane < HELD; lane++)
            {
                if (lane_bit(exec, lane))
                {
                    uint at_vertex = ld(117u + lane) * stride;
                    [loop] for (uint k = 0u; k < 9u; k++)
                    {
                        uint word = fetch_dword(vertex_base, at_vertex + FETCH_AT[k]).x;
                        uint byte = (word >> FETCH_SHIFT[k]) & 255u;
                        st(FETCH_TO[k] + lane, FETCH_KIND[k] == 0u ? word : UNORM8[byte]);
                    }
                }
            }
        }
        store_pair(4u, uint2(0x1u, 0x4c4b0000u));
        go = 1u;
    }
    return uint2(go, stop);
}

uint2 at_1()
{
    uint go = 1u;
    uint stop = RUNNING;
    // v_mov_b32_e32 v20, v4
    uint refused = 0u;
    uint2 exec = pair(EXEC);
    uint2 mask_in = uint2(0u, 0u);
    uint2 mask = uint2(0u, 0u);
    uint2 written = uint2(0u, 0u);
    {
        [unroll] for (uint lane = 0u; lane < HELD; lane++)
        {
            if (lane_bit(exec, lane))
            {
                uint a = ld(118u + lane);
                uint b = 0u;
                lane_result[lane] = v_mov_b32(a, b);
                written |= lane_mask(lane);
            }
        }
    }
    if (outside_launched())
    {
        refused = 1u;
    }
    if (refused == 1u)
    {
        stop = 4u;
    }
    else
    {
        write_lanes(127u, written);
        go = 2u;
    }
    return uint2(go, stop);
}

uint2 at_2()
{
    uint go = 2u;
    uint stop = RUNNING;
    // s_endpgm
    stop = ENDED;
    return uint2(go, stop);
}

void run()
{
    uint pc = 0u;
    uint steps = 0u;
    uint stop = RUNNING;
    [fastopt] while (stop == RUNNING)
    {
        if (steps == STEP_LIMIT)
        {
            stop = STEP_LIMITED;
        }
        else
        {
            steps++;
            uint2 next = uint2(pc, NO_CASE);
            [branch] switch (pc)
            {
                case 0u:
                next = at_0();
                break;
                case 1u:
                next = at_1();
                break;
                case 2u:
                next = at_2();
                break;
            }
            pc = next.x;
            stop = next.y;
        }
    }
    st(STATUS, stop);
    st(AT, pc);
    st(STEPS, steps);
}

// Counts the lane as stopped, by its status: the step limit, a reason of
// the program's, or an export with no meaning where the run ended.
void count_stop()
{
    uint status = ld(STATUS);
    uint slot = STOP_NO_MEANING;
    if (status == STEP_LIMITED)
    {
        slot = STOP_STEP_LIMIT;
    }
    else if (status != ENDED)
    {
        slot = STOP_FIRST_REASON + status - 1u;
    }
    InterlockedAdd(stops[slot], 1u);
}

// The state as the draw launches the wave: the launch block's scalar head
// (`launch`, declared with `memory`), zero elsewhere, EXEC the one lane.
void begin()
{
    for (uint i = 0u; i < WAVE_DWORDS; i++)
    {
        state[i] = i < LAUNCH_DWORDS ? launch[i] : 0u;
    }
    st(EXEC, 1u);
    st(EXEC + 1u, 0u);
}

bool written(uint first)
{
    return (ld(first) & EXPORT_WRITTEN) != 0u;
}

uint enabled(uint first)
{
    return ld(first) >> EXPORT_ENABLE_SHIFT & 15u;
}

bool compressed(uint first)
{
    return (ld(first) & EXPORT_COMPR) != 0u;
}

bool valid_mask(uint first)
{
    return (ld(first) & EXPORT_VM) != 0u;
}

bool active(uint first)
{
    return (ld(first + EXPORT_LANES_AT) & 1u) != 0u;
}

uint source(uint first, uint index)
{
    return ld(first + EXPORT_VALUES_AT + index);
}

// The dwords of the export at first, zero where a source is not enabled.
uint4 sources(uint first)
{
    uint enable = enabled(first);
    uint4 on = uint4(enable & 1u, enable >> 1 & 1u, enable >> 2 & 1u, enable >> 3 & 1u);
    uint4 dwords = uint4(source(first, 0u), source(first, 1u), source(first, 2u), source(first, 3u));
    return dwords * on;
}

// An active lane's colour from the export at first, read by format as
// export::meaning reads it; ok is cleared where it has none, and a channel
// the export gives no value is zero.
float4 colour(uint first, uint format, inout bool ok)
{
    uint enable = enabled(first);
    bool packed = format == FORMAT_FP16_ABGR;
    if (compressed(first) != packed || enable == 0u)
    {
        ok = false;
    }
    uint4 dwords = sources(first);
    if (packed)
    {
        // Each dword is enabled by its two bits, both or neither: red and green
        // in source 0's register, blue and alpha in source 2's.
        uint low = enable & 3u;
        uint high = enable >> 2 & 3u;
        if ((low != 0u && low != 3u) || (high != 0u && high != 3u))
        {
            ok = false;
        }
        return f16tof32(uint4(dwords.x & 0xffffu, dwords.x >> 16, dwords.z & 0xffffu, dwords.z >> 16));
    }
    // The sources each 32-bit format takes.
    uint takes = 0u;
    if (format == FORMAT_R32)
    {
        takes = 1u;
    }
    else if (format == FORMAT_GR32 || format == FORMAT_AR32)
    {
        takes = 3u;
    }
    else if (format == FORMAT_ABGR32)
    {
        takes = 15u;
    }
    if ((enable & ~takes) != 0u)
    {
        ok = false;
    }
    float4 value = asfloat(dwords);
    // 32_AR: alpha is in dword 1.
    return format == FORMAT_AR32 ? float4(value.x, 0.0f, 0.0f, value.y) : value;
}

struct Vertex
{
    float4 position : SV_Position;
};

Vertex main(uint vertex : SV_VertexID)
{
    begin();
    st(117u, vertex);
    run();
    Vertex result;
    bool ok = ld(STATUS) == ENDED;
    ok = false;
    uint4 position = uint4(0u, 0u, 0u, 0u);
    if (!ok)
    {
        count_stop();
    }
    result.position = asfloat(ok ? position : uint4(0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u));
    return result;
}
