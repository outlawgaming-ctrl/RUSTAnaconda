//! Temporary: which part of a typed store's commit loop FXC refuses.

use super::compile;
use crate::corpus;
use anaconda_shader::{lower_compute, PROFILE};

#[allow(dead_code)]
fn body_of(h: &str, head: &str, body: &str) -> String {
    let start = h.find(head).unwrap();
    let open = start + h[start..].find("\n{\n").unwrap() + 3;
    let close = open + h[open..].find("\n}\n").unwrap();
    format!("{}{}{}", &h[..open], body, &h[close..])
}

#[test]
fn probe_typed_store_commit() {
    let h = lower_compute(&corpus::writing_programs()[1], corpus::STEP_LIMIT).hlsl;
    let call = "typed_store(0u, facts, false, 0u, add_pair(uint2(ld(119u + lane), 0u), 0u), 0u, uint4(ld(183u + lane), 0u, 0u, 0u), places, values, masks);\n                    typed_write(places, values, masks);";
    assert!(h.contains(call), "{h}");
    let commit = |body: &str| h.replace(call, body);
    let copy = {
        let start = h.find("uint typed_store(").unwrap();
        let end = start + h[start..].find("\n}\n").unwrap() + 3;
        h[start..end].replace("uint typed_store(", "uint typed_store_copy(")
    };
    let variants = [
        ("as is", h.clone()),
        ("result used", commit("uint got2 = typed_store(0u, facts, false, 0u, add_pair(uint2(ld(119u + lane), 0u), 0u), 0u, uint4(ld(183u + lane), 0u, 0u, 0u), places, values, masks);\nif (got2 == 0u)\n{\ntyped_write(places, values, masks);\n}")),
        ("copy of function", commit(&call.replace("typed_store(", "typed_store_copy(")).replace("void typed_write(", &format!("{copy}\nvoid typed_write("))),
        ("constant data", commit(&call.replace("uint4(ld(183u + lane), 0u, 0u, 0u)", "uint4(1u, 0u, 0u, 0u)"))),
        ("constant offset", commit(&call.replace("add_pair(uint2(ld(119u + lane), 0u), 0u)", "uint2(4u, 0u)"))),
        ("no check loop call", h.replacen("uint got = typed_store(0u, facts, false, 0u, add_pair(uint2(ld(119u + lane), 0u), 0u), 0u, uint4(ld(183u + lane), 0u, 0u, 0u), places, values, masks);", "uint got = 0u;", 1)),
        ("no unroll attr on c", h.replace("[unroll] for (uint c = 0u; c < 4u; c++)", "for (uint c = 0u; c < 4u; c++)")),
        ("no init loop", h.replace("[unroll] for (uint n = 0u; n < 4u; n++)", "for (uint n = 0u; n < 4u; n++)")),
        ("commit is the check", commit("uint got = typed_store(0u, facts, false, 0u, add_pair(uint2(ld(119u + lane), 0u), 0u), 0u, uint4(ld(183u + lane), 0u, 0u, 0u), places, values, masks);\nif (got != 0u && refused == 0u)\n{\nrefused = 4u + got;\n}")),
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
