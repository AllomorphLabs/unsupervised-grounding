"""Candidate symmetry-free (noise-floor) versions of the ring world (decisions 26 and 33): for each,
the nearest relabellings to a symmetry, by violation rate. A good noise-floor world has none close.

Relabellings searched: every permutation of the four objects, with and without the agent swap and
the place mirror (96 in all); rotations of the ring move the feeding place and are far from
symmetries. CPU only; run with the GPU hidden.

    uv run python scripts/worlds/noise_floor.py runs/worlds/noise-floor.json
"""

import itertools
import json
import sys
import time
from fractions import Fraction

from grounding.sim.symmetry import Relabel, violation_rate
from grounding.sim.visits import visit_weights
from grounding.sim.world import explore
from grounding.sim.worlds import ring

LENGTHS = {n: 1 / 41 for n in range(20, 61)}
CANDIDATES = {
    # Tried (runs/worlds/noise-floor-first.json, noise-floor-wide.json, 30 November): takes
    # 1:1:3:1 nearest 1.8%; 1:2:4:8, 3.4%; 1:3:9:27, 3.9%; 1:4:16:64, 3.6%. Taking is rare, so
    # take weights level off; drop weights set how long each object is carried.
    "agent 3, mirror 3, drops 27:9:3:1": dict(agent=3, mirror=3, drops=(27, 9, 3, 1)),
    "agent 3, mirror 3, takes 1:3:9:27, drops 27:9:3:1": dict(
        agent=3, mirror=3, takes=(1, 3, 9, 27), drops=(27, 9, 3, 1)
    ),
}
out = []
for name, args in CANDIDATES.items():
    t0 = time.time()
    w = ring(
        **{
            k: (tuple(Fraction(x) for x in v) if k in ("takes", "drops") else Fraction(v))
            for k, v in args.items()
        }
    )
    k = explore(w)
    vw = visit_weights(w, k, LENGTHS)
    rates = []
    for ag, pl in itertools.product(((0, 1), (1, 0)), ((0, 1, 2, 3), (0, 3, 2, 1))):
        for ob in itertools.permutations(range(4)):
            r = Relabel(ag, ob, pl)
            if r == Relabel((0, 1), (0, 1, 2, 3), (0, 1, 2, 3)):
                continue
            rates.append((violation_rate(w, r, k, vw), str(r)))
    rates.sort()
    row = {"world": name, "nearest": rates[:6], "seconds": round(time.time() - t0)}
    out.append(row)
    print(json.dumps(row), flush=True)
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
