//! Temporary: which part of a typed store's commit loop FXC refuses.

use super::compile;
use crate::corpus;
use anaconda_shader::{lower_compute, PROFILE};

fn body_of(h: &str, head: &str, body: &str) -> String {
    let start = h.find(head).unwrap();
    let open = start + h[start..].find("\n{\n").unwrap() + 3;
    let close = open + h[open..].find("\n}\n").unwrap();
    format!("{}{}{}", &h[..open], body, &h[close..])
}

#[test]
fn probe_typed_store_commit() {
    let h = lower_compute(&corpus::writing_programs()[1], corpus::STEP_LIMIT).hlsl;
    let tw = "void typed_write(";
    let mm = "void memory_merge(";
    let variants = [
        ("as is", h.clone()),
        (
            "no typed_write call",
            h.replace("typed_write(places, values, masks);\n", ""),
        ),
        (
            "typed_write = memory_store",
            body_of(&h, tw, "memory_store(places[0], values[0]);"),
        ),
        (
            "typed_write = merge const place",
            body_of(
                &h,
                tw,
                "memory_merge(uint2(0u, PLACE_FIRST), values[0], masks[0]);",
            ),
        ),
        (
            "typed_write = merge const value",
            body_of(&h, tw, "memory_merge(places[0], 5u, 0xffu);"),
        ),
        (
            "merge = memory_store",
            body_of(&h, mm, "memory_store(place, value);"),
        ),
        (
            "merge = InterlockedOr only",
            body_of(
                &h,
                mm,
                "uint old;\nmemory.InterlockedOr(place.x * DWORD_BYTES, value & mask, old);",
            ),
        ),
        (
            "one channel",
            h.replace(
                "[unroll] for (uint c = 0u; c < 4u; c++)",
                "[unroll] for (uint c = 0u; c < 1u; c++)",
            ),
        ),
        (
            "break -> no break",
            h.replace(
                "        if (c >= count)\n        {\n            break;\n        }\n",
                "",
            ),
        ),
    ];
    let mut out = String::new();
    for (name, text) in variants {
        let got = match compile(&text, PROFILE) {
            Ok(_) => "OK".to_string(),
            Err(e) => e.lines().next().unwrap_or("").to_string(),
        };
        out += &format!("PROBE {name}: {got}\n");
    }
    panic!("{out}");
}
