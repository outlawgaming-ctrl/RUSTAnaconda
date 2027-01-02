// The mem_dword and mem_place of a wide vertex entry that may write one of
// the regions it reads (lib.rs, PRELUDE_STORED; docs/shader-draw-form.md
// §12.4 step 130), in place of regions_read.hlsl's.

// The first region that gives the dword at `address`, as its number and 1
// more, or 0 for none, in z, with the dword it holds in x and the dword's
// index in y: the last region tried first, and a 32-bit address answered by
// the first LAUNCH_LOW_REGIONS, as regions_read.hlsl's mem_dword says.
uint3 mem_found(uint2 address)
{
    uint answering = address.y == 0u ? launch[LAUNCH_LOW_REGIONS] : MEMORY_REGIONS;
    uint3 found = uint3(0u, 0u, 0u);
    uint2 at;
    TRY_REGIONS;
    return found;
}

// Whether region `number`, as mem_found gives it, is the one written.
bool is_written(uint number)
{
    return number != 0u && number == launch[LAUNCH_WRITTEN_REGION];
}

// The dword of the memory at `address`, with y 1 when it is given and
// dword-aligned, else 0 and 0. The region written is read through the buffer
// that writes it, at index 0 when it is another's.
uint2 mem_dword(uint2 address)
{
    uint3 found = mem_found(address);
    bool own = is_written(found.z);
    uint stored = stores_to.Load((own ? found.y : 0u) * DWORD_BYTES);
    return uint2(own ? stored : found.x, found.z != 0u ? 1u : 0u);
}

// Where a write puts the dword at `address`: its index in the region written,
// or nowhere when another region gives it, or none.
uint2 mem_place(uint2 address)
{
    uint3 found = mem_found(address);
    return is_written(found.z) ? uint2(found.y, PLACE_FIRST) : uint2(0u, PLACE_NOT_GIVEN);
}
