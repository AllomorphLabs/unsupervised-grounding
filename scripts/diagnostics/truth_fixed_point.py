"""Diagnostic (uses hidden/; development pairs only): is the true-frame model a fixed point of the
method's own EM?

Loads the states main_halves.py saved (HALVES_SAVE), starts a fit from the true-frame model (and,
as a control, from the method's own fit), and runs the method's iterations on the fit episodes
as ``Fit.fit`` does after its split step (filter, exact objects if the variant uses them, update).
After each iteration: the method's own score on the selection episodes (higher is better) and
accuracy up to symmetry on the score episodes. GPU.

    GRID_CFG=<config> uv run python scripts/diagnostics/truth_fixed_point.py PAIR STATES \
        "things;places" [variant=I] [iterations=N] [start=fit,oracle]
"""

import copy
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from oracle_objective_lib import setup  # noqa: E402

from grounding.align.decipher import GridFitMixin, GridMatching, make_fit  # noqa: E402
from grounding.analysis.score import lang_truth, score_predictions  # noqa: E402
from grounding.render.grid.frames import decode  # noqa: E402
from grounding.sim.symmetry import automorphisms  # noqa: E402
from grounding.sim.world import state_to_array  # noqa: E402

pair, states = Path(sys.argv[1]), Path(sys.argv[2])
th, pl = sys.argv[3].split(";")
m = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
opt = dict(a.split("=", 1) for a in sys.argv[4:] if "=" in a)
vi, n_it = int(opt.get("variant", 0)), int(opt.get("iterations", 6))
starts = opt.get("start", "oracle,fit").split(",")
# freeze=summary keeps the summary model as it started (only the word tables update);
# freeze=tables keeps the word tables (only the summary model updates)
freeze = opt.get("freeze", "")
# exact=0: the update learns from the filter's own paths, without exact object inference
use_exact = opt.get("exact", "1") == "1"
S = setup(pair)
cfg, D = S["cfg"], S["D"]
if cfg.fit_variants:
    cfg = replace(cfg, **cfg.fit_variants[vi])
    D.cfg = cfg
    D._edit_plan = None
data, key, world = S["data"], S["key"], S["world"]
group = automorphisms(world)
saved = torch.load(states, map_location="cuda", weights_only=False)
last = cfg.iterations  # iterations numbered as at the end of a fit


def measure(f):
    sel = [f.run(S["batches"]["select"], seed=q)[1] for q in (11, 12)]
    frames, positions = f.decode(S["batches"]["score"])
    pred = np.stack([state_to_array(decode(world, x, key)) for x in frames])
    r = score_predictions(world, group, pred, lang_truth(data, positions))
    comp = " ".join(f"{k.split()[0][:5]}:{v:.2f}" for k, v in r["components"].items())
    return float(np.mean(sel)), r["modulo_symmetry"], comp


for start in starts:
    f = make_fit(D, m)
    f.__dict__.update(saved["oracle" if start == "oracle" else "fit"])
    s, a, c = measure(f)
    print(
        f"FIXED {start:6s} freeze={freeze or '-'} exact={int(use_exact)} it 0: selection {s:.4f}, "
        f"accuracy {a:.3f}  {c}",
        flush=True,
    )
    for k in range(n_it):
        t0 = time.time()
        it = last + k
        paths, ll = f.run(S["batches"]["fit"], seed=it + 1000 * cfg.seed)
        if use_exact and cfg.exact_objects_from and isinstance(f, GridFitMixin):
            from grounding.align.objects import exact_paths

            paths = exact_paths(f, paths)
        keep = {k: f.__dict__[k] for k in ("t", "sig") if k in f.__dict__}
        keep = {k: copy.deepcopy(v) for k, v in keep.items()}
        g0 = f.gauss
        f.update(paths, it)
        if freeze == "summary":
            f.gauss = g0
        elif freeze == "tables":
            f.__dict__.update(keep)
        del paths
        s, a, c = measure(f)
        print(
            f"FIXED {start:6s} freeze={freeze or '-'} exact={int(use_exact)} it {k + 1}: fit "
            f"{ll:.4f}, selection {s:.4f}, accuracy {a:.3f}  "
            f"{c} ({time.time() - t0:.0f}s)",
            flush=True,
        )
