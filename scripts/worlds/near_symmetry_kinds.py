"""Candidate near-symmetry levels of three kinds and two mechanisms (pre-registration, H3 (b)):

- the place mirror broken through the dynamics alone (``mirror_flow``), with how often the meadow
  and the tower are visited, and how often each is gone to, checked to stay equal;
- the object swap (bead, pin) broken through how readily each is taken (``takes``) or dropped
  (``drops``).

For each world: the violation rate and symmetry cost of the broken swap, the other two swaps'
violation rates (which must stay 0), and the visit shares and expected "goes to" counts of the
meadow and the tower. Deterministic and CPU-only; visit weights use episode lengths uniform on
20-60, as the corpora do.

    uv run python scripts/worlds/near_symmetry_kinds.py runs/worlds/near-symmetry-kinds.json
"""

import json
import sys
import time
from fractions import Fraction

from grounding.sim.symmetry import Relabel, evidence_rate, violation_rate
from grounding.sim.visits import visit_weights
from grounding.sim.world import explore
from grounding.sim.worlds import FORD, MEADOW, TOWER, ring

LENGTHS = {n: 1 / 41 for n in range(20, 61)}
SWAPS = {
    "agent swap": Relabel((1, 0), (0, 1, 2, 3), (0, 1, 2, 3)),
    "place mirror": Relabel((0, 1), (0, 1, 2, 3), (0, 3, 2, 1)),
    "object swap": Relabel((0, 1), (0, 1, 3, 2), (0, 1, 2, 3)),
}
WEIGHTS = ("11/10", "3/2", "2", "3", "5")
# Take rates only: the object swap needs heavier weights to reach the upper range, and the
# fractional ones match the ladder's symmetry costs (technical decision 42).
HEAVY = ("10", "20", "50", "6/5", "5/4", "5/2", "9/4")
SWEEPS = [(f"mirror_flow {w}", {"mirror_flow": Fraction(w)}, "place mirror") for w in WEIGHTS]
SWEEPS += [(f"takes {w}", {"takes": (1, 1, Fraction(w), 1)}, "object swap") for w in WEIGHTS]
SWEEPS += [(f"drops {w}", {"drops": (1, 1, Fraction(w), 1)}, "object swap") for w in WEIGHTS]
SWEEPS += [(f"takes {w}", {"takes": (1, 1, Fraction(w), 1)}, "object swap") for w in HEAVY]
if len(sys.argv) > 2:
    SWEEPS = [s for s in SWEEPS if s[0].startswith(sys.argv[2])]


def place_shares(kernels, weights):
    """Share of agent-steps spent at the meadow and the tower, and expected 'go to' events per step
    into each."""
    at = {MEADOW: 0.0, TOWER: 0.0}
    go = {MEADOW: 0.0, TOWER: 0.0}
    for s, k in kernels.items():
        w = weights[s]
        for p in s.pos:
            if p in at:
                at[p] += w / len(s.pos)
        for (e, _), prob in k.items():
            if e.verb == "go" and e.place in go:
                go[e.place] += w * float(prob)
    return at, go


out_path = sys.argv[1]
rows = []
for name, args, broken in SWEEPS:
    t0 = time.time()
    w = ring(**args)
    k = explore(w)
    vw = visit_weights(w, k, LENGTHS)
    at, go = place_shares(k, vw)
    row = {"world": name, "broken": broken, "states": len(k)}
    for sname, r in SWAPS.items():
        row[sname] = {"violation": violation_rate(w, r, k, vw)}
        if sname == broken:
            row[sname]["cost"] = evidence_rate(w, r, k, vw)
    row["meadow_share"], row["tower_share"] = at[MEADOW], at[TOWER]
    row["go_meadow"], row["go_tower"] = go[MEADOW], go[TOWER]
    row["seconds"] = round(time.time() - t0)
    rows.append(row)
    print(json.dumps(row), flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
_ = FORD
