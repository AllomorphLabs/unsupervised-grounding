"""Diagnostic (uses hidden/; development pairs only): what can the words alone carry?

Loads the states main_halves.py saved (HALVES_SAVE) and decodes the score episodes with no summary
model, with the fit's word tables and with the true-frame word tables. If the true-frame tables
read the agents' places well from words alone, the words carry that information and a blank-start
fit's failure to learn from them is a learning problem. GPU.

    GRID_CFG=<config> uv run python scripts/diagnostics/words_ceiling.py PAIR STATES \
        "things;places" [variant=I]
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from oracle_objective_lib import setup  # noqa: E402

from grounding.align.decipher import GridMatching, make_fit  # noqa: E402
from grounding.analysis.score import lang_truth, score_predictions  # noqa: E402
from grounding.render.grid.frames import decode  # noqa: E402
from grounding.sim.symmetry import automorphisms  # noqa: E402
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
group = automorphisms(world)
saved = torch.load(states, map_location="cuda", weights_only=False)
for label in ("fit", "oracle"):
    for summary in (False, True):
        f = make_fit(D, m)
        f.__dict__.update(saved[label])
        if not summary:
            f.gauss = None
        frames, positions = f.decode(S["batches"]["score"])
        pred = np.stack([state_to_array(decode(world, x, key)) for x in frames])
        r = score_predictions(world, group, pred, lang_truth(data, positions))
        comp = " ".join(f"{k.split()[0][:5]}:{v:.2f}" for k, v in r["components"].items())
        tables = "true-frame" if label == "oracle" else "fit's"
        print(
            f"WORDS {tables:10s} tables, summary {'on ' if summary else 'off'}: accuracy "
            f"{r['modulo_symmetry']:.3f}  {comp}",
            flush=True,
        )
