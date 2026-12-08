// The index of `address` in the third region, as region_index gives it:
// none for a wave given two regions, whose block holds no third header.
uint2 third_index(uint2 address)
{
    return MEMORY_REGIONS > 2u ? region_index(LAUNCH_REGION2, address) : uint2(0u, 0u);
}

// The dword of the memory at `address`, with y 1 when it is given and
// dword-aligned, else 0 and 0: from the first region that gives it.
uint2 mem_dword(uint2 address)
{
    uint2 first = region_index(LAUNCH_REGION, address);
    uint2 second = region_index(LAUNCH_REGION1, address);
    uint2 third = third_index(address);
    // A root view has no bounds, and the compiler may run both sides of a
    // branch, so each read stays inside its region (index 0 when not
    // given).
    uint value = first.y != 0u ? memory_load(first.x) : second.y != 0u ? memory1_load(second.x) : memory2_load(third.x);
    bool given = (first.y | second.y | third.y) != 0u;
    return given ? uint2(value, 1u) : uint2(0u, 0u);
}

// Where a write puts the dword at `address`: x its index in its region and
// y the region, PLACE_FIRST, PLACE_SECOND or PLACE_THIRD (the first that
// gives it, as mem_dword reads it), or y PLACE_NOT_GIVEN.
uint2 mem_place(uint2 address)
{
    uint2 first = region_index(LAUNCH_REGION, address);
    uint2 second = region_index(LAUNCH_REGION1, address);
    uint2 third = third_index(address);
    uint2 place = third.y != 0u ? uint2(third.x, PLACE_THIRD) : uint2(0u, PLACE_NOT_GIVEN);
    place = second.y != 0u ? uint2(second.x, PLACE_SECOND) : place;
    return first.y != 0u ? uint2(first.x, PLACE_FIRST) : place;
}

