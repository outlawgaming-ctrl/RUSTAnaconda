// What an entry that learns from its stops keeps and reads, before its
// mem_dword: a wide compute entry's (regions_wide.hlsl) and a draw's
// (regions_learned.hlsl).

// The first address in its bounds that mem_dword gave nothing for in the
// step the wave runs, and whether there is one: run() clears it at each. The
// entry reports it where the wave stops for memory not given (compute.rs,
// report_miss; docs/shader-draw-form.md §12.4 step 56).
static uint2 missed = uint2(0u, 0u);
static uint missed_set = 0u;

// Shader model 6 alone: FXC takes no array of buffers indexed by a value
// of a lane's own, and reads __SHADER_TARGET_MAJOR as 0. So one text
// serves both compilers, and an entry FXC compiled reads its regions alone.
#if __SHADER_TARGET_MAJOR >= 6
// The held commits that earlier stops named, of this compute program or of
// any draw, sorted by base and read alone (docs/shader-draw-form.md §12.4
// steps 123 and 134). learned_word gives the dwords of their list: how many,
// then each one's header as a region's.
ByteAddressBuffer learned[LEARNED_MOST] : register(t0, space1);

// The dword of the learned commit that holds `address`, as mem_dword gives
// it: a search by halves for the last base not past the address, then that
// one header's test. [loop], as DXC takes half as long again over it
// unrolled. The list is read through a root view, which has no bounds: an
// index past the count reads the list's first dwords, never past its end.
uint2 learned_dword(uint2 address)
{
    uint count = learned_word(0u);
    uint last = 0u;
    [loop] for (uint by = LEARNED_MOST / 2u; by > 0u; by >>= 1u)
    {
        uint at = last + by;
        uint header = at < count ? 1u + at * REGION_DWORDS : 0u;
        uint2 base = uint2(learned_word(header), learned_word(header + 1u));
        bool past = at >= count || base.y > address.y || (base.y == address.y && base.x > address.x);
        last = past ? last : at;
    }
    uint found = count != 0u ? 1u + last * REGION_DWORDS : 0u;
    uint2 base = uint2(learned_word(found), learned_word(found + 1u));
    uint low = address.x - base.x;
    uint high = address.y - base.y - (address.x < base.x ? 1u : 0u);
    uint index = low / DWORD_BYTES;
    uint2 dword = uint2(0u, 0u);
    // An address whose high half is 0 names no one commit: a region answers
    // it by its low half (region_index).
    if (count != 0u && address.y != 0u && high == 0u && (low & 3u) == 0u && index < learned_word(found + 2u))
    {
        uint value = learned[NonUniformResourceIndex(last)].Load(index * DWORD_BYTES);
        dword = uint2(value, 1u);
    }
    return dword;
}
#endif

// The dword at `address`, which no region gives, as mem_dword gives it.
uint2 learned_or_missed(uint2 address)
{
    uint2 dword = uint2(0u, 0u);
#if __SHADER_TARGET_MAJOR >= 6
    dword = learned_dword(address);
#endif
    if (dword.y == 0u && missed_set == 0u)
    {
        missed = address;
        missed_set = 1u;
    }
    return dword;
}

