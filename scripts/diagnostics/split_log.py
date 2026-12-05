"""Diagnostic (uses hidden/; development pairs only): what the split step does to a saved fit.

Loads a fit saved just before its split step (fit_trace.py's ``iteration-NN-before-split.pt``),
names every unit fact, runs the split step with its log printed (effect sizes, weak facts, each
trial), and scores the fit before and after: the method's own score on the selection episodes
and accuracy up to symmetry with each fact's. GPU.

    uv run python scripts/diagnostics/split_log.py PAIR CONFIG STATE "things;places" \
        [variant=I] [set:KEY=VALUE ...]
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import (
    DecipherConfig,
    GridDecipherer,
    GridMatching,
    make_batches,
    make_fit,
    sample,
    standardise,
)
from grounding.analysis.labels import load_key
from grounding.analysis.score import _world_spec, lang_truth, score_predictions
from grounding.models.train import load_model
from grounding.render.grid.frames import GridKey, decode
from grounding.runs.record import read_record
from grounding.sim.symmetry import automorphisms
from grounding.sim.world import state_to_array
from grounding.sim.worlds import make_world

pair, state = Path(sys.argv[1]), Path(sys.argv[3])
cfg = DecipherConfig.from_yaml(Path(sys.argv[2]))
th, pl = sys.argv[4].split(";")
m = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
rest = sys.argv[5:]
vi = next((int(a[8:]) for a in rest if a.startswith("variant=")), None)
if vi is not None and cfg.fit_variants:
    cfg = replace(cfg, **cfg.fit_variants[vi])
over = {}
for a in rest:
    if a.startswith("set:"):
        k, v = a[4:].split("=", 1)
        t = type(getattr(cfg, k))
        over[k] = (v.lower() == "true") if t is bool else t(v)
cfg = replace(cfg, **over)
D = GridDecipherer(pair, cfg, "cuda")
data = pair / "data"
eps = sample(D.lang, read_record(data).seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, "cuda")
batches = {k: make_batches(D.lang, v, cfg, lm, "cuda") for k, v in eps.items()}
mu, sd = standardise(batches["fit"])
standardise(batches["select"], mu, sd)
standardise(batches["score"], mu, sd)
del lm
key = GridKey.from_dict(load_key(data)["grid"])
world = make_world(**_world_spec(pair))
group = automorphisms(world)
names = {"things": list(m.things), "places": list(m.places)}
print(f"SPLIT overrides {over}; matching {m}", flush=True)
print("SPLIT unit facts (index: unit; thing k = the k-th thing found in the frames):", flush=True)
for j, u in enumerate(D.units.units):
    print(f"SPLIT   {j}: {u}", flush=True)


def measure(f, label):
    sel = [f.run(batches["select"], seed=q)[1] for q in (11, 12)]
    frames, positions = f.decode(batches["score"])
    pred = np.stack([state_to_array(decode(world, x, key)) for x in frames])
    r = score_predictions(world, group, pred, lang_truth(data, positions))
    comp = " ".join(f"{k}:{v:.2f}" for k, v in r["components"].items())
    print(f"SPLIT {label}: selection {np.mean(sel):.4f}, accuracy {r['modulo_symmetry']:.3f}  "
          f"{comp}", flush=True)  # fmt: skip


f = make_fit(D, m)
f.__dict__.update(torch.load(state, map_location="cuda", weights_only=False)["state"])
# which unit facts carry each agent's hunger: the agents' appearance units
measure(f, "before split")
f.split(batches["fit"], log=lambda s: print(f"SPLIT log {s}", flush=True))
measure(f, "after split")
