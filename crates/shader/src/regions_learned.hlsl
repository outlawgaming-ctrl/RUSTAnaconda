
// The mem_dword of a draw's entry that learns from its stops (lib.rs,
// LaneLaunch::learns; docs/shader-draw-form.md §12.4 step 134), after the
// one it has in place of it, region_dword: that of regions_read.hlsl or
// regions_stored.hlsl, renamed.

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

