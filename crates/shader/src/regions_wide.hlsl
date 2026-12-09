// A wide compute entry's mem_dword and mem_place (lib.rs, PRELUDE_WIDE;
// docs/shader-draw-form.md §12.4 step 46), in place of regions.hlsl's:
// one test of each region's header, up to MEMORY_REGIONS, through
// region_header, region_place and region_load, which the entry declares
// with its regions (compute.rs, written_memory). This is the only prelude
// text kept twice: regions.hlsl stays as every other entry had it, byte
// for byte, so their compiled code and the drivers' caches of it do not
// change.

// The last address mem_dword gave nothing for, and whether there is one:
// the entry reports it once its wave stops (compute.rs, REPORT_MISS;
// docs/shader-draw-form.md §12.4 step 56). The last, not the first: a
// load wholly past its bound still asks for its dword and reads 0, and
// the load that stops the wave is the last one asked.
static uint2 missed = uint2(0u, 0u);
static uint missed_set = 0u;

// The dword of the memory at `address`, with y 1 when it is given and
// dword-aligned, else 0 and 0: from the first region that gives it. The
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

