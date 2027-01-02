// How every entry reads the memory its waves are given, and where a write
// to it goes (docs/shader-draw-form.md §12.4 step 137). An entry declares
// MEMORY_REGIONS regions, and before this text region_load and region_place,
// by which a region is read and written by its number (lib.rs,
// region_functions).

// Where the header of region `n` is in the launch block (state.rs,
// launch_region).
uint region_header(uint n)
{
    return n == 0u ? LAUNCH_REGION : n == 1u ? LAUNCH_REGION1 : LAUNCH_REGION2 + (n - 2u) * REGION_DWORDS;
}

// The first region that gives the dword at `address`, as its number in y
// with the dword's index in it in x, or MEMORY_REGIONS and 0 when none does.
// Where the launch block holds how many regions answer a 32-bit address
// (LAUNCH_LOW_REGIONS, 0 in an entry whose every region does), only those
// are asked for one: the root view, the tables and the buffers based below
// 4 GiB. Any other would serve its own bytes to a load through a launch
// register filled with 0.
// One test in a loop, and one read of the region it finds: every function
// that reads memory has a copy of this, and with eight regions' tests and
// reads unrolled there DXC took up to thirty times as long.
uint2 region_of(uint2 address)
{
    uint answering = MEMORY_REGIONS;
    if (LAUNCH_LOW_REGIONS != 0u && address.y == 0u)
    {
        answering = launch[LAUNCH_LOW_REGIONS];
    }
    uint2 found = uint2(0u, MEMORY_REGIONS);
    [loop] for (uint n = 0u; n < answering && found.y == MEMORY_REGIONS; n++)
    {
        uint2 at = region_index(region_header(n), address);
        if (at.y != 0u)
        {
            found = uint2(at.x, n);
        }
    }
    return found;
}

// The dword of the memory at `address`, with y 1 when it is given and
// dword-aligned, else 0 and 0: from the first region that gives it.
uint2 mem_dword(uint2 address)
{
    uint2 at = region_of(address);
    uint2 dword = uint2(0u, 0u);
    if (at.y < MEMORY_REGIONS)
    {
        dword = uint2(region_load(at.y, at.x), 1u);
    }
    return dword;
}

// Where a write puts the dword at `address`: x its index in the region that
// gives it, as mem_dword reads it, and y that region's place (region_place),
// or y PLACE_NOT_GIVEN.
uint2 mem_place(uint2 address)
{
    uint2 at = region_of(address);
    return uint2(at.x, at.y < MEMORY_REGIONS ? region_place(at.y) : PLACE_NOT_GIVEN);
}

