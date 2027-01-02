
// The 16-bit typed loads' and stores' helpers (anaconda_wave::memory,
// Typed::narrowed and Typed::widened), added after the prelude to a
// program the first time one of its instructions is a d16 form. `facts`
// are a typed format's, as typed_bits reads them.

// `facts` for a d16 load, 0 where it is refused (Typed::loaded): a half float
// does not hold every scaled number of 16 bits.
uint d16_loaded(uint facts)
{
    return typed_number(facts) >= TYPED_USCALED && typed_channel_bytes(facts) == 2u ? 0u : facts;
}

// The 16 bits a d16 load makes of `value`, a dword the 32-bit load gives.
uint typed_narrowed(uint value, uint facts)
{
    uint number = typed_number(facts);
    bool single = number == TYPED_FLOAT;
    // An integer clamped; a single float toward zero; a quotient, rounded
    // up to any halfway point it is at, to the nearest from a unit below.
    // One call for the last two, as FXC inlines every call. The signed
    // limits are decimal: a hexadecimal literal is unsigned to FXC, and so
    // would the clamp be.
    return number == TYPED_UINT ? min(value, 0xffffu)
        : number == TYPED_SINT ? asuint(clamp(asint(value), -32768, 32767)) & 0xffffu
        : half_rounded(single ? value : value - min(value, 1u), single);
}

// The dword `bits`, a d16 store's 16 bits of a channel, stand for.
uint typed_widened(uint bits, uint facts)
{
    uint number = typed_number(facts);
    return number == TYPED_UINT ? bits
        : number == TYPED_SINT ? (bits ^ HALF_SIGN) - HALF_SIGN
        : widened_half(bits);
}
