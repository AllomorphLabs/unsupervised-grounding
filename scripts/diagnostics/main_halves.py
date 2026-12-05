"""Diagnostic (uses hidden/; development pairs only): at a main world's size, where does object
reading fail, given the true matching?

Fits the given matching with a config's chosen fit variant, then decodes the score episodes four
ways (as hunger_halves.py, entry 101): the fit; with word tables fitted to the TRUE frames; with a
summary model fitted to the true frames; and the true-frame model itself (the ceiling of what the
emissions and summary model can express). Prints accuracy up to symmetry and each fact's.

    GRID_CFG=<config> uv run python scripts/diagnostics/main_halves.py PAIR RAW_PAIR \
        "things;places" [variant=I]
"""

import copy
import os
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from oracle_objective_lib import setup  # noqa: E402

from grounding.align.decipher import GridMatching, make_fit  # noqa: E402
from grounding.align.units import canonical_frames, find_units  # noqa: E402
from grounding.analysis.score import lang_truth, score_predictions  # noqa: E402
from grounding.data.load import load_obs  # noqa: E402
from grounding.render.grid.frames import EpisodeRenderer, decode  # noqa: E402
from grounding.sim.symmetry import automorphisms  # noqa: E402
from grounding.sim.world import state_from_array, state_to_array  # noqa: E402

pair, raw = Path(sys.argv[1]), Path(sys.argv[2])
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
raw_units = find_units(load_obs(raw / "data"))
print(f"MAIN HALVES {pair}, variant {vi}, matching {m}", flush=True)

fit = make_fit(D, m)
fit.fit(S["batches"]["fit"], log=lambda s: None)

rng = np.random.default_rng(0)
N = cfg.particles
paths = []
for b in S["batches"]["fit"]:
    Tm, Be = b.real.shape
    traj = torch.zeros(Be * N, Tm, D.d, dtype=torch.uint8, device="cuda")
    mv = torch.zeros(Be * N, Tm, dtype=torch.bool, device="cuda")
    for e in range(Be):
        n = int(b.real[:, e].sum())
        truth = lang_truth(data, b.ends[e][:n])
        pen = EpisodeRenderer(world, key, rng)
        frames = [pen.start(state_from_array(world, truth[0]))]
        frames += [pen.step(state_from_array(world, truth[t])) for t in range(1, n)]
        fr = torch.tensor(canonical_frames(np.stack(frames), raw_units), dtype=torch.uint8,
                          device="cuda")  # fmt: skip
        moved = torch.zeros(Tm, dtype=torch.bool, device="cuda")
        moved[1:n] = (fr[1:] != fr[:-1]).any(1)
        rows = torch.arange(N, device="cuda") + e * N
        traj[rows, :n] = fr
        mv[rows] = moved
    paths.append((b, traj, mv))
oracle = make_fit(D, m)
for it in range(max(cfg.summary_from, 6)):
    oracle.update(paths, it)
del paths

words_true = copy.copy(fit)
words_true.__dict__ = dict(fit.__dict__)
for k in ("t", "sig"):
    if k in oracle.__dict__:
        words_true.__dict__[k] = oracle.__dict__[k]
summary_true = copy.copy(fit)
summary_true.__dict__ = dict(fit.__dict__)
summary_true.__dict__["gauss"] = oracle.gauss
group = automorphisms(world)
for label, f in (("fit", fit), ("true word tables", words_true),
                 ("true summary model", summary_true), ("true-frame model", oracle)):  # fmt: skip
    frames, positions = f.decode(S["batches"]["score"])
    pred = np.stack([state_to_array(decode(world, x, key)) for x in frames])
    r = score_predictions(world, group, pred, lang_truth(data, positions))
    comp = {k: round(v, 2) for k, v in r["components"].items()}
    print(f"MAIN HALVES {label:20s} {r['modulo_symmetry']:.3f} {json.dumps(comp)}", flush=True)

# Does the method's own objective prefer the truth? Each reading's mean log-likelihood per
# sentence on the selection episodes (higher is better; the search keeps the higher), with the
# summaries and from the words alone; and the learned states, saved for later analyses.
out = Path(os.environ.get("HALVES_SAVE", "")) if os.environ.get("HALVES_SAVE") else None
for label, f in (("fit", fit), ("true word tables", words_true),
                 ("true summary model", summary_true), ("true-frame model", oracle)):  # fmt: skip
    full = [f.run(S["batches"]["select"], seed=q)[1] for q in (11, 12)]
    words = [f.run(S["batches"]["select"], seed=q, use_summary=False)[1] for q in (11, 12)]
    print(f"MAIN HALVES SCORE {label:20s} selection {np.mean(full):.4f} "
          f"({full[0]:.4f}, {full[1]:.4f}); words only {np.mean(words):.4f} "
          f"({words[0]:.4f}, {words[1]:.4f})", flush=True)  # fmt: skip
if out is not None:
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"fit": fit.learned(), "oracle": oracle.learned()}, out / "halves_states.pt")
    print(f"saved {out / 'halves_states.pt'}", flush=True)
