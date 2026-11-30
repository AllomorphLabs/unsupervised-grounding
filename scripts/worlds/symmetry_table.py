"""The symmetry table for the main worlds (technical decision 33): for each switched version of the
base world, its automorphism group and the violation rate and symmetry cost of the three swaps.

Deterministic and CPU-only (run with the GPU hidden). Visit weights use episode lengths uniform on
20-60, as the corpora do; uniform weights are the sensitivity check.

    uv run python scripts/worlds/symmetry_table.py runs/worlds/symmetry-table.json
"""

import json
import sys
import time
from fractions import Fraction

from grounding.sim.symmetry import Relabel, automorphisms, evidence_rate, violation_rate
from grounding.sim.visits import uniform_weights, visit_weights
from grounding.sim.world import explore
from grounding.sim.worlds import ring

LENGTHS = {n: 1 / 41 for n in range(20, 61)}
SWAPS = {
    "agent swap": Relabel((1, 0), (0, 1, 2, 3), (0, 1, 2, 3)),
    "place mirror": Relabel((0, 1), (0, 1, 2, 3), (0, 3, 2, 1)),
    "object swap": Relabel((0, 1), (0, 1, 3, 2), (0, 1, 2, 3)),
}
# Which switch to sweep, and its weights. 1 is the exact base world.
SWEEPS = [("base", {})]
SWEEPS += [(f"mirror {w}", {"mirror": w}) for w in ("21/20", "11/10", "5/4", "3/2", "2", "3", "5")]
SWEEPS += [(f"agent {w}", {"agent": w}) for w in ("21/20", "11/10", "5/4", "3/2", "2", "3", "5")]

out_path = sys.argv[1]
rows = []
for name, args in SWEEPS:
    t0 = time.time()
    w = ring(**{k: Fraction(v) for k, v in args.items()})
    k = explore(w)
    vw, uw = visit_weights(w, k, LENGTHS), uniform_weights(k)
    row = {"world": name, "states": len(k)}
    if name == "base":
        row["automorphisms"] = len(automorphisms(w, k))
    for sname, r in SWAPS.items():
        row[sname] = {
            "violation": violation_rate(w, r, k, vw),
            "violation_uniform": violation_rate(w, r, k, uw),
            "cost": evidence_rate(w, r, k, vw),
        }
    row["seconds"] = round(time.time() - t0)
    rows.append(row)
    print(json.dumps(row), flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
