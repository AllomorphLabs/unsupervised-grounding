"""Diagnostic (entry 111; uses hidden/): of an object's wrong places, how many are a swap with a
near-twin object (each decoded where the other truly is)?

    uv run python scripts/diagnostics/stone_apple.py <pair> <decode .npz> <object> <twin>
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from grounding.analysis.labels import load_key
from grounding.analysis.score import _world_spec, lang_truth
from grounding.render.grid.frames import GridKey, decode
from grounding.sim.world import AT, HELD, state_from_array
from grounding.sim.worlds import make_world

pair, f, a, b = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
data = pair / "data"
key = GridKey.from_dict(load_key(data)["grid"])
world = make_world(**_world_spec(pair))
z = np.load(pair / f)
pred = [decode(world, x, key) for x in z["frames"]]
truth = [state_from_array(world, t) for t in lang_truth(data, z["positions"])]
oa, ob = world.objects.index(a), world.objects.index(b)
c = Counter()
for t, p in zip(truth, pred, strict=True):
    if p.loc[oa] == t.loc[oa]:
        continue
    swap = p.loc[oa] == t.loc[ob] and p.loc[ob] == t.loc[oa]
    half = p.loc[oa] == t.loc[ob]
    kind = t.loc[oa][0]
    c[
        (
            "lying" if kind == AT else "held" if kind == HELD else "other",
            "swap with " + b if swap else ("where the " + b + " is" if half else "elsewhere"),
        )
    ] += 1
n = sum(c.values())
print(f"{a}: {n} wrong of {len(truth)} sentences ({n / len(truth):.3f})")
for k, v in c.most_common():
    print(f"  true {k[0]:6s} decoded {k[1]:28s} {v / n:.2f}")
