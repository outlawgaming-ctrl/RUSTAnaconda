// The mem_dword and mem_place of a mesh shader's waves (lib.rs,
// PRELUDE_READ; docs/shader-draw-form.md §12.4 step 86), in place of
// regions.hlsl's: one test of each region's header, up to MEMORY_REGIONS,
// through region_header and region_load, which the entry declares with its
// regions (lib.rs, read_memory).

// The dword of the memory at `address`, with y 1 when it is given and
// dword-aligned, else 0 and 0: from the first region that gives it. The
// last region is tried first, so an earlier one that gives it replaces
// it. Only the first LAUNCH_LOW_REGIONS regions answer a 32-bit address,
// those of the root view, the tables and the buffers based below 4 GiB:
// any other would serve its own bytes to a load through a launch register
// filled with 0. A root view has no bounds, and the compiler may run both
// sides of a select, so each read stays inside its region (index 0 when
// not given; region_load reads every other region at index 0).
uint2 mem_dword(uint2 address)
{
    uint answering = address.y == 0u ? launch[LAUNCH_LOW_REGIONS] : MEMORY_REGIONS;
    uint value = 0u;
    uint given = 0u;
    [unroll] for (uint n = MEMORY_REGIONS; n > 0u; n--)
    {
        uint2 at = region_index(region_header(n - 1u), address);
        at = n <= answering ? at : uint2(0u, 0u);
        value = at.y != 0u ? region_load(n - 1u, at.x) : value;
        given |= at.y;
    }
    return given != 0u ? uint2(value, 1u) : uint2(0u, 0u);
}

// Where a write puts the dword at `address`: nowhere, as these waves are
// given no writable memory and their stores stop by name.
uint2 mem_place(uint2 address)
{
    return uint2(0u, PLACE_NOT_GIVEN);
}

