#!/usr/bin/env python3
"""Turn `bcpack-fit` reports into the measured BC1 window table, a best guess.

    python3 -I tools/bcpack-fit/window_table.py <window report> <copies report> <out json>

The reports (`bcpack-fit window`, `bcpack-fit copies`) stay on the player's
machine (DATA-RULES.md); the table they yield, with one provenance row per
slot, goes to crates/bcpack/data/measured/bc1_window.json (clean BCPack
tables plan, step 4). It is not exact: no in-file evidence pins every slot,
so the decoder reads it only with ANACONDA_BC1_WINDOW_GUESS. Reads no
reference table.

Per slot, in order:
  seed       the seed passes the order check and the copy rule (trusted);
  fit        the fit has more than WEAK code-0 votes, or there is no seed,
             and the copy rule leaves its value open;
  pattern    the seed moved by the most common seed error (FAMILY, ranked
             by how often the kept fits show it) that the copy rule leaves
             open;
  seed kept  no FAMILY move the bitmaps cover is open, but the seed is.

The copies report maps only values within L1 4 of a row's centre (its
"zeros" bitmap), so a value outside both of a slot's maps counts as ruled
out and is never picked.
"""

import itertools
import json
import sys
from collections import Counter

WIDTHS = [32, 64, 32, 32, 64, 32]
# The copies report's box, in its order (R0 most significant), and the cells
# its "zeros" bitmap covers: L1 distance <= 4 from the row's centre.
BOX = list(itertools.product(range(-2, 3), repeat=6))
NEAR = [o for o in BOX if sum(map(abs, o)) <= 4]
assert len(NEAR) == 1145
# The shape of most seed errors seen on the open slots: per channel c0
# +0/+1, c1 0/-1/-2.
FAMILY = [
    f
    for f in itertools.product((0, 1), (0, 1), (0, 1), (0, -1, -2), (0, -1, -2), (0, -1, -2))
    if any(f)
]
# Fits with this many code-0 votes or fewer were right on 9 of 16 trusted slots.
WEAK = 8

ABOUT = (
    "BC1 preset endpoint window: slot s = [R0, G0, B0, R1, G1, B1] read by a "
    "back reference before block 0 (slot (i - d) mod 256). A best guess, not "
    "exact: the decoder reads it only with ANACONDA_BC1_WINDOW_GUESS. Made by "
    "tools/bcpack-fit/window_table.py from `bcpack-fit window` and `bcpack-fit "
    "copies` reports on the player's stores (clean BCPack tables plan, step "
    "4). source: seed = the clean seed (bcpack-rs 10bb2c3), kept where the "
    "encoder's endpoint order allows it and the copy rule (the encoder takes "
    "the nearest exact endpoint copy) rules it out nowhere; fit = the order "
    "fit, where it had more than 8 code-0 votes and the copy rule leaves it "
    "open; pattern = the seed moved by the most common seed error the copy "
    "rule leaves open; seed kept = no such move within L1 4 of the seed is "
    "open but the seed is, though its differences fail the order check. "
    "open = values in the box (of 15625, +-2 per field) around the seed "
    "where trusted, else around the fit, that the copy rule leaves open; "
    "votes = code-0 "
    "blocks the fit's differences make equal; fit_agrees = the pattern pick "
    "equals the fit. null = never read (slot 0)."
)


def add(v, o):
    return tuple((v[k] + o[k]) % WIDTHS[k] for k in range(6))


def offset(v, c):
    return tuple((v[k] - c[k] + WIDTHS[k] // 2) % WIDTHS[k] - WIDTHS[k] // 2 for k in range(6))


def survivors(row):
    """Values near the row's centre that no passed-over reference rules out."""
    n = len(row["zeros"]) * 4
    bits = int(row["zeros"], 16)
    return {add(row["centre"], o) for j, o in enumerate(NEAR) if bits >> (n - 1 - j) & 1}


def table(window, copies):
    fits = {r["slot"]: r["value"] for r in window["slots"]}
    votes = {r["slot"]: (r["votes"] or [None, [0, 0]])[1][0] for r in window["slots"]}
    rows = {r["slot"]: r for r in copies["slots"]}
    by_seed = {r["slot"]: r for r in copies["by_seed"]}
    alive = {}
    for s, r in rows.items():
        assert r["fit"] == fits[s], f"slot {s}: the reports fit differently"
        if not r["trusted"]:
            alive[s] = survivors(r) | (survivors(by_seed[s]) if s in by_seed else set())

    def strong(s):
        return votes[s] > WEAK or rows[s]["seed"] is None

    def kept_fit(s):
        return strong(s) and tuple(rows[s]["fit"]) in alive[s]

    prior = Counter(
        offset(rows[s]["fit"], rows[s]["seed"]) for s in alive if kept_fit(s) and rows[s]["seed"]
    )
    rank = sorted(FAMILY, key=lambda f: (-prior[f], sum(map(abs, f)), f))
    slots = [None] * 256
    for s, r in sorted(rows.items()):
        seed, fit = r["seed"], tuple(r["fit"])
        extra = {}
        if r["trusted"]:
            value, source = seed, "seed"
        else:
            guess = seed and next((add(seed, f) for f in rank if add(seed, f) in alive[s]), None)
            extra = {"votes": votes[s], "fit_agrees": guess == fit}
            if kept_fit(s):
                value, source = fit, "fit"
            elif guess:
                value, source = guess, "pattern"
            elif seed and tuple(seed) in alive[s]:
                value, source = seed, "seed kept"
            else:
                raise SystemExit(f"slot {s}: the copy rule leaves nothing open")
        slots[s] = {"value": list(value), "source": source, "open": r["left"][0], **extra}
    return {"about": ABOUT, "slots": slots}


def write(t, path):
    # One slot per line, as the seed file has it.
    lines = ["{", '  "about": ' + json.dumps(t["about"]) + ",", '  "slots": [']
    body = [json.dumps(s, separators=(", ", ": ")) for s in t["slots"]]
    lines += ["    " + b + ("," if i < 255 else "") for i, b in enumerate(body)]
    lines += ["  ]", "}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def self_test():
    def row(slot, centre, seed, fit, open_, trusted=False):
        bits = "".join("1" if add(centre, o) in open_ else "0" for o in NEAR) + "0" * 7
        zeros = "%0288x" % int(bits, 2)
        return {"slot": slot, "centre": list(centre), "seed": seed and list(seed),
                "fit": list(fit), "trusted": trusted, "left": [len(open_), 0], "zeros": zeros}

    assert survivors(row(9, (1,) * 6, None, (1,) * 6, {(1,) * 6, (2, 1, 1, 1, 1, 1)})) == {
        (1,) * 6, (2, 1, 1, 1, 1, 1)}
    p1, p2 = (0, 0, 0, 0, -1, 0), (0, 1, 0, 0, -1, 0)
    far = (1, 1, 0, -2, -1, 0)  # in FAMILY, L1 5: outside the bitmaps
    sd = (5, 9, 5, 4, 8, 4)
    on = lambda f: add(sd, f)
    off_fit = add(sd, (0, 0, 1, 0, 0, 0))
    slots = [
        row(1, sd, sd, on(p1), {sd}, trusted=True),
        # Strong fits the copy rule keeps: two show p2, one p1, so p2 ranks
        # first though p1 is the smaller move.
        row(2, on(p2), sd, on(p2), {on(p1), on(p2)}),
        row(3, on(p2), sd, on(p2), {on(p2)}),
        row(4, on(p1), sd, on(p1), {on(p1)}),
        # Strong fit ruled out: the most common open seed error wins.
        row(5, off_fit, sd, off_fit, {on(p2), on(p1)}),
        row(6, off_fit, sd, off_fit, {on(p1)}),
        # Exactly WEAK votes: the fit, kept by the copy rule, loses to the
        # pattern; one vote more and it stands.
        row(7, on(p1), sd, on(p1), {on(p1), on(p2)}),
        row(11, on(p2), sd, on(p2), {on(p1), on(p2)}),
        # No FAMILY move inside the maps is open: the seed is kept.
        row(8, (9,) * 6, sd, (9,) * 6, {sd, on(far)}),
        # No seed: even a weak fit stands.
        row(10, (3,) * 6, None, (3,) * 6, {(3,) * 6}),
    ]
    votes = {7: WEAK, 8: 2, 10: 2, 11: WEAK + 1}
    window = {"slots": [{"slot": r["slot"], "value": r["fit"],
                         "votes": [None, [votes.get(r["slot"], 50), 0]]} for r in slots]}
    t = table(window, {"slots": slots, "by_seed": [row(8, sd, sd, (9,) * 6, {sd})]})["slots"]
    got = {s: (t[s]["source"], tuple(t[s]["value"])) for s in range(256) if t[s]}
    assert got == {
        1: ("seed", sd), 2: ("fit", on(p2)), 3: ("fit", on(p2)), 4: ("fit", on(p1)),
        5: ("pattern", on(p2)), 6: ("pattern", on(p1)), 7: ("pattern", on(p2)),
        8: ("seed kept", sd), 10: ("fit", (3,) * 6), 11: ("fit", on(p2)),
    }, got
    assert t[0] is None and "votes" not in t[1] and t[2]["fit_agrees"] and not t[7]["fit_agrees"]


if __name__ == "__main__":
    self_test()
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    reports = []
    for path in sys.argv[1:3]:
        with open(path, encoding="utf-8") as f:
            reports.append(json.load(f))
    write(table(reports[0], reports[1]["copies"]), sys.argv[3])
