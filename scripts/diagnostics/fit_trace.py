"""Diagnostic (uses hidden/; development pairs only): how a fit gets where it ends.

Fits one matching from a blank start (as oracle_fit.py), saving its state after every iteration,
then scores each saved state: the method's own score on the selection episodes (higher is better),
accuracy up to symmetry and each fact's on the score episodes. Shows when seeds part ways and when
a fact is lost. GPU.

    uv run python scripts/diagnostics/fit_trace.py PAIR CONFIG OUT "things;places" \
        [variant=I] [set:KEY=VALUE ...] [every=N]
"""

import sys
import time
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

pair, out = Path(sys.argv[1]), Path(sys.argv[3])
cfg = DecipherConfig.from_yaml(Path(sys.argv[2]))
th, pl = sys.argv[4].split(";")
m = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
rest = sys.argv[5:]
vi = next((int(a[8:]) for a in rest if a.startswith("variant=")), None)
every = next((int(a[6:]) for a in rest if a.startswith("every=")), 1)
if vi is not None and cfg.fit_variants:
    cfg = replace(cfg, **cfg.fit_variants[vi])
over = {}
for a in rest:
    if a.startswith("set:"):
        k, v = a[4:].split("=", 1)
        t = type(getattr(cfg, k))
        over[k] = (v.lower() == "true") if t is bool else t(v)
cfg = replace(cfg, **over)
print(f"TRACE {pair} variant {vi} overrides {over}", flush=True)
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

t0 = time.time()
f = make_fit(D, m)
f.fit(batches["fit"], log=lambda s: None, checkpoints=out)
print(f"TRACE fitted ({time.time() - t0:.0f}s)", flush=True)
for p in sorted(out.glob("iteration-*.pt")):
    if "before-split" in p.name:
        continue
    it = int(p.stem.split("-")[1])
    if it % every and it != cfg.iterations:
        continue
    g = make_fit(D, m)
    g.__dict__.update(torch.load(p, map_location="cuda", weights_only=False)["state"])
    sel = [g.run(batches["select"], seed=q)[1] for q in (11, 12)]
    frames, positions = g.decode(batches["score"])
    pred = np.stack([state_to_array(decode(world, x, key)) for x in frames])
    r = score_predictions(world, group, pred, lang_truth(data, positions))
    comp = " ".join(f"{k}:{v:.2f}" for k, v in r["components"].items())
    print(
        f"TRACE it {it:2d}: selection {np.mean(sel):.4f}, accuracy {r['modulo_symmetry']:.3f}  "
        f"{comp}",
        flush=True,
    )
