"""Every same-kind transposition's violation rate and symmetry cost in every main-condition world
(pre-registration, H3 (d)): which entity pairs each world predicts to be confused, published
before the conditions run.

A transposition exchanges two agents, two places or two objects and leaves everything else in
place. Its violation rate is 0 if it is a symmetry; below the registered 10% threshold its pair is
predicted. Deterministic and CPU-only (run with the GPU hidden); visit weights use episode lengths
uniform on 20-60, as the corpora do. Rows are written as they finish; a part of the list can be
run by passing a prefix of world names.

    uv run python scripts/worlds/transpositions.py runs/worlds/transpositions.json [prefix]
"""

import json
import sys
import time
from itertools import combinations

from grounding.sim.symmetry import Relabel, evidence_rate, violation_rate
from grounding.sim.visits import visit_weights
from grounding.sim.world import explore
from grounding.sim.worlds import rehearsal, ring

LENGTHS = {n: 1 / 41 for n in range(20, 61)}
NOISE = {"agent": 3, "mirror": 3, "takes": (1, 3, 9, 27), "drops": (27, 9, 3, 1)}
WORLDS = [
    ("base", ring, {}),
    *[(f"ladder {w}", ring, {"mirror": w}) for w in ("11/10", "3/2", "3", "5")],
    *[(f"flow {w}", ring, {"mirror_flow": w}) for w in ("11/10", "3/2", "3")],
    *[(f"objects {w}", ring, {"takes": (1, 1, w, 1)}) for w in ("5/4", "9/4", "10")],
    *[(f"intervention {w}", ring, {"agent": w}) for w in ("5/4", "2", "5")],
    ("noise floor", ring, NOISE),
    ("no pin", ring, {"drop": ("pin",)}),
    ("no bead", ring, {"drop": ("bead",)}),
    ("no feeding", ring, {"feeding": False}),
    ("no breaking", ring, {"breaking": False}),
    ("smaller", ring, {"drop": ("pear",)}),
    ("richer", ring, {"extra_place": True}),
    ("rehearsal", rehearsal, {}),
]
if len(sys.argv) > 2:
    WORLDS = [w for w in WORLDS if w[0].startswith(sys.argv[2])]


def swap(n, i, j):
    p = list(range(n))
    p[i], p[j] = j, i
    return tuple(p)


def transpositions(w):
    na, no, np_ = len(w.agents), len(w.objects), len(w.places)
    ida, ido, idp = tuple(range(na)), tuple(range(no)), tuple(range(np_))
    for i, j in combinations(range(na), 2):
        yield "agents", w.agents[i], w.agents[j], Relabel(swap(na, i, j), ido, idp)
    for i, j in combinations(range(np_), 2):
        yield "places", w.places[i], w.places[j], Relabel(ida, ido, swap(np_, i, j))
    for i, j in combinations(range(no), 2):
        yield "objects", w.objects[i], w.objects[j], Relabel(ida, swap(no, i, j), idp)


out_path = sys.argv[1]
rows = []
for name, make, args in WORLDS:
    t0 = time.time()
    w = make(**args)
    k = explore(w)
    vw = visit_weights(w, k, LENGTHS)
    for kind, a, b, r in transpositions(w):
        row = {
            "world": name,
            "kind": kind,
            "pair": [a, b],
            "violation": violation_rate(w, r, k, vw),
            "cost": evidence_rate(w, r, k, vw),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    done = {"world": name, "states": len(k), "seconds": round(time.time() - t0)}
    print(json.dumps(done), flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
