"""States and automorphism groups of the overlap sweep's worlds and the calibration world (decision
33). CPU only; run with the GPU hidden.

    uv run python scripts/worlds/structure.py runs/worlds/structure.json
"""

import json
import sys
import time

from grounding.sim.symmetry import automorphisms
from grounding.sim.world import explore
from grounding.sim.worlds import calibration, ring

WORLDS = {
    "calibration": calibration(),
    "ring without pin": ring(drop=("pin",)),
    "ring without bead": ring(drop=("bead",)),
    "ring without feeding": ring(feeding=False),
    "ring with the cairn": ring(extra_place=True),
}
out = []
for name, w in WORLDS.items():
    t0 = time.time()
    k = explore(w)
    group = automorphisms(w, k)
    row = {
        "world": name,
        "states": len(k),
        "automorphisms": len(group),
        "group": [str(r) for r in group],
        "seconds": round(time.time() - t0),
    }
    out.append(row)
    print(json.dumps(row), flush=True)
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
