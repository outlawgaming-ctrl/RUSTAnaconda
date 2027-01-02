
// The mem_dword of an entry that learns from its stops (lib.rs,
// Lowered::learns; docs/shader-draw-form.md §12.4 steps 123 and 134):
// regions.hlsl's is renamed region_dword there.

// The dword of the memory at `address`, with y 1 when it is given and
// dword-aligned, else 0 and 0: from a region, else from the learned commit
// that holds it.
uint2 mem_dword(uint2 address)
{
    uint2 dword = region_dword(address);
    if (dword.y == 0u)
    {
        dword = learned_or_missed(address);
    }
    return dword;
}

