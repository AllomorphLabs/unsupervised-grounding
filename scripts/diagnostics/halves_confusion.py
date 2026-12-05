"""Diagnostic (uses hidden/; development pairs only): which wrong values does decoding pick?

Loads the states main_halves.py saved (HALVES_SAVE), decodes the score episodes with the fit and
with the true-frame model, and prints, per fact, the commonest (true value -> decoded value)
errors, and where in the episode the errors fall. GPU.

    GRID_CFG=<config> uv run python scripts/diagnostics/halves_confusion.py PAIR STATES \
        "things;places" [variant=I]
"""

import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from oracle_objective_lib import setup  # noqa: E402

from grounding.align.decipher import GridMatching, make_fit  # noqa: E402
from grounding.analysis.score import components, lang_truth  # noqa: E402
from grounding.render.grid.frames import decode  # noqa: E402
from grounding.sim.world import state_to_array  # noqa: E402

pair, states = Path(sys.argv[1]), Path(sys.argv[2])
th, pl = sys.argv[3].split(";")
m = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
vi = next((int(a[8:]) for a in sys.argv[4:] if a.startswith("variant=")), 0)
S = setup(pair)
cfg, D = S["cfg"], S["D"]
if cfg.fit_variants:
    cfg = replace(cfg, **cfg.fit_variants[vi])
    D.cfg = cfg
    D._edit_plan = None
data, key, world = S["data"], S["key"], S["world"]
saved = torch.load(states, map_location="cuda", weights_only=False)
parts = components(world)
names = {"agents": world.agents, "places": world.places, "objects": world.objects}
print(f"world: agents {world.agents}, places {world.places}, objects {world.objects}")
print(f"components: {parts}")
for label in ("fit", "oracle"):
    f = make_fit(D, m)
    f.__dict__.update(saved[label])
    frames, positions = f.decode(S["batches"]["score"])
    pred = np.stack([state_to_array(decode(world, x, key)) for x in frames])
    truth = lang_truth(data, positions)
    # each sentence's index within its episode
    labels_pos = np.asarray(positions)
    print(f"\n=== {label}: {len(pred)} sentences")
    for name, cols in parts.items():
        wrong = ~np.all(pred[:, cols] == truth[:, cols], axis=1)
        c = Counter(
            (tuple(truth[i, cols].tolist()), tuple(pred[i, cols].tolist()))
            for i in np.flatnonzero(wrong)
        )
        tv = Counter(tuple(truth[i, cols].tolist()) for i in range(len(truth)))
        print(f"  {name}: {wrong.mean():.3f} wrong; truth values {dict(tv.most_common(8))}")
        for (t, p), n in c.most_common(6):
            print(f"      true {t} -> decoded {p}: {n} ({n / max(1, wrong.sum()):.0%} of errors)")
    allw = ~np.all(pred == truth, axis=1)
    print(f"  any fact wrong: {allw.mean():.3f}")
    np.savez(states.parent / f"confusion_{label}.npz", pred=pred, truth=truth, positions=labels_pos)
