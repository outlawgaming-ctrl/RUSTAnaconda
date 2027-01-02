// A wide compute entry's mem_dword and mem_place (lib.rs, PRELUDE_WIDE;
// docs/shader-draw-form.md §12.4 step 46), in place of regions.hlsl's:
// one test of each region's header, up to MEMORY_REGIONS, through
// region_header, region_place and region_load, which the entry declares
// with its regions (compute.rs, written_memory). regions.hlsl stays as
// every other entry had it, byte for byte, so their compiled code and the
// drivers' caches of it do not change.

// The last address mem_dword gave nothing for, and whether there is one:
// the entry reports it once its wave stops (compute.rs, REPORT_MISS;
// docs/shader-draw-form.md §12.4 step 56). The last, not the first: a
// load wholly past its bound still asks for its dword and reads 0, and
// the load that stops the wave is the last one asked.
static uint2 missed = uint2(0u, 0u);
static uint missed_set = 0u;

// Shader model 6 alone: FXC takes no array of buffers indexed by a value
// of a lane's own, and reads __SHADER_TARGET_MAJOR as 0. So one text
// serves both compilers, and an entry FXC compiled reads its regions alone.
#if __SHADER_TARGET_MAJOR >= 6
// The held commits this program's earlier stops named, sorted by base and
// read alone (docs/shader-draw-form.md §12.4 step 123): their count is in
// the launch block at LAUNCH_LEARNED, then each one's header as a region's.
ByteAddressBuffer learned[LEARNED_MOST] : register(t0, space1);

// The dword of the learned commit that holds `address`, as mem_dword gives
// it: a search by halves for the last base not past the address, then that
// one header's test. [loop], as DXC takes half as long again over it
// unrolled. The launch block is a root view too: an index past the count
// reads the block's first dwords, never past its end.
uint2 learned_dword(uint2 address)
{
    uint count = launch[LAUNCH_LEARNED];
    uint last = 0u;
    [loop] for (uint by = LEARNED_MOST / 2u; by > 0u; by >>= 1u)
    {
        uint at = last + by;
        uint header = at < count ? LAUNCH_LEARNED + 1u + at * REGION_DWORDS : 0u;
        uint2 base = uint2(launch[header], launch[header + 1u]);
        bool past = at >= count || base.y > address.y || (base.y == address.y && base.x > address.x);
        last = past ? last : at;
    }
    uint found = count != 0u ? LAUNCH_LEARNED + 1u + last * REGION_DWORDS : 0u;
    uint2 at = region_index(found, address);
    uint2 dword = uint2(0u, 0u);
    // region_index widens an address whose high half is 0, which names no
    // one commit.
    if (count != 0u && address.y != 0u && at.y != 0u)
    {
        uint value = learned[NonUniformResourceIndex(last)].Load(at.x * DWORD_BYTES);
        dword = uint2(value, 1u);
    }
    return dword;
}
#endif

// The dword of the memory at `address`, with y 1 when it is given and
// dword-aligned, else 0 and 0: from the first region that gives it, else
// from the learned commit that holds it. The
// last region is tried first, so an earlier one that gives it replaces
// it. A root view has no bounds, and the compiler may run both sides of a
// select, so each read stays inside its region (index 0 when not given;
// region_load reads every other region at index 0).
uint2 mem_dword(uint2 address)
{
    uint value = 0u;
    uint given = 0u;
    [unroll] for (uint n = MEMORY_REGIONS; n > 0u; n--)
    {
        uint2 at = region_index(region_header(n - 1u), address);
        value = at.y != 0u ? region_load(n - 1u, at.x) : value;
        given |= at.y;
    }
#if __SHADER_TARGET_MAJOR >= 6
    if (given == 0u)
    {
        uint2 dword = learned_dword(address);
        value = dword.x;
        given = dword.y;
    }
#endif
    if (given == 0u)
    {
        missed = address;
        missed_set = 1u;
    }
    return given != 0u ? uint2(value, 1u) : uint2(0u, 0u);
}

// Where a write puts the dword at `address`: x its index in its region and
// y the region's place, PLACE_FIRST, PLACE_SECOND, PLACE_THIRD and on (the
// first that gives it, as mem_dword reads it), or y PLACE_NOT_GIVEN.
uint2 mem_place(uint2 address)
{
    uint2 place = uint2(0u, PLACE_NOT_GIVEN);
    [unroll] for (uint n = MEMORY_REGIONS; n > 0u; n--)
    {
        uint2 at = region_index(region_header(n - 1u), address);
        place = at.y != 0u ? uint2(at.x, region_place(n - 1u)) : place;
    }
    return place;
}

