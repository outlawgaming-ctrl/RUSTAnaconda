#!/usr/bin/env python3
"""Turn a `bcpack-fit window` report into the measured BC1 window table.

    python3 -I tools/bcpack-fit/window_table.py <window report> <out json>

The report stays on the player's machine (DATA-RULES.md); the table it
yields, with one provenance row per slot, goes to
crates/bcpack/data/measured/bc1_window.json (clean BCPack tables plan, step
4). Per slot the value is the report's fit. Where the fit's level on a
channel was a free pick among tied levels (no transparent block voted), and
the seed ties with the fit on every channel (`seed_fits`), the seed's level
is kept instead: the seed is an independent clean fit (mip-1 consistency),
so it is the better tie-break than the lowest level. Slots no block starts
from stay null. Reads no reference table.
"""

import json
import sys

ABOUT = (
    "BC1 preset endpoint window: slot s = [R0, G0, B0, R1, G1, B1] read by a "
    "back reference before block 0 (slot (i - d) mod 256). Measured on the "
    "player's stores by `bcpack-fit window` (census 5; clean BCPack tables "
    "plan, step 4): per slot, the channel differences whose equal blocks are "
    "most likely (blocks of only index code 0 mostly have c0 == c1, blocks "
    "of code 3 with another code almost never; both rates measured on "
    "table-free blocks), then each "
    "channel's level by maximum likelihood of the encoder's endpoint order "
    "(c0 > c1 per set of codes used, measured on table-free blocks), with "
    "ties settled by all-transparent blocks (endpoints (0, 0)), else by the "
    "clean seed (bcpack-rs commit 10bb2c3, MIT OR Apache-2.0, a mip-1 fit "
    "made before any reference values entered that project) where it ties. "
    "Row fields: blocks (starting from the slot, even/odd stores), "
    "delta_source, votes (blocks of only code 0 and of code 3 with another "
    "code that the chosen differences make equal, and their lead in nats), "
    "margin (nats per channel), ties (levels tied per channel), halves_agree "
    "(the split halves pick the same levels), violations (code-3 blocks with "
    "c0 < c1 per channel), tie_break (channels settled by the seed), "
    "seed_equal. null = no block starts from the slot (slot 0 is never read)."
)


def table(report):
    rows = {r["slot"]: r for r in report["slots"]}
    slots = []
    for s in range(256):
        r = rows.get(s)
        if s == 0 or r is None:
            slots.append(None)
            continue
        value = list(r["value"])
        tie_break = []
        seed = r.get("seed")
        if seed is not None and r.get("seed_fits"):
            for c in range(3):
                free = r["ties"][c] > 1 and r["zero"][c] is None
                if free and seed[c] != value[c]:
                    value[c], value[c + 3] = seed[c], seed[c + 3]
                    tie_break.append(c)
        votes = r["votes"]
        slots.append(
            {
                "value": value,
                "blocks": r["blocks"],
                "delta_source": r["delta_source"],
                "votes": None if votes is None else votes[1:],
                "margin": r["margin"],
                "ties": r["ties"],
                "halves_agree": r["halves_agree"],
                "violations": r["violations"],
                "tie_break": tie_break,
                "seed_equal": seed is not None and value == seed,
            }
        )
    return {"about": ABOUT, "slots": slots}


def write(t, path):
    # One slot per line, as the seed file had it.
    lines = ["{", '  "about": ' + json.dumps(t["about"]) + ",", '  "slots": [']
    body = [json.dumps(s, separators=(", ", ": ")) for s in t["slots"]]
    lines += ["    " + b + ("," if i < 255 else "") for i, b in enumerate(body)]
    lines += ["  ]", "}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def self_test():
    row = {
        "slot": 1, "blocks": [3, 4], "delta_source": "votes",
        "votes": [[1, 1, 1], [5, 0], 10.4], "value": [2, 0, 7, 3, 1, 8],
        "margin": [0.0, 4.0, 0.0], "ties": [3, 1, 2], "halves_agree": True,
        "violations": [0, 0, 0], "zero": [None, None, [7, 2, 0, 2]],
        "seed": [5, 0, 9, 6, 1, 10], "seed_fits": True,
    }
    t = table({"slots": [row]})
    s = t["slots"][1]
    # Red was a free pick: the seed's level wins; blue had transparent votes.
    assert s["value"] == [5, 0, 7, 6, 1, 8] and s["tie_break"] == [0], s
    assert t["slots"][0] is None and t["slots"][2] is None
    row["seed_fits"] = False
    assert table({"slots": [row]})["slots"][1]["value"] == row["value"]


if __name__ == "__main__":
    self_test()
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as f:
        write(table(json.load(f)), sys.argv[2])
