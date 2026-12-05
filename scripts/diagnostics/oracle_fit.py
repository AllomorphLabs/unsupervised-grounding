"""Diagnostic (uses hidden/; development pairs only): given the true matching, does the method's
selection prefer it at a main world's size?

Fits the given matchings on a pair with a config's first fit variant (as the search fits a
finalist), then for each reports the selection score (the search's own criterion) and, using
hidden/ only to evaluate, the decoded accuracy up to symmetry. Matchings are given as
"things;places" with comma-separated word numbers, or "best" for the matching whose raw counts
fit best; ``variant=I`` picks the config's fit variant and ``set:KEY=VALUE`` overrides a setting
(development only). GPU.

    uv run python scripts/diagnostics/oracle_fit.py PAIR CONFIG MATCHING [MATCHING ...]
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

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

pair, cfg_path = Path(sys.argv[1]), Path(sys.argv[2])
cfg = DecipherConfig.from_yaml(cfg_path)
vi = next((int(a[8:]) for a in sys.argv[3:] if a.startswith("variant=")), 0)
if cfg.fit_variants:
    cfg = replace(cfg, **cfg.fit_variants[vi])
# set:KEY=VALUE overrides a setting (development only), e.g. set:train_episodes=512
over = {}
for a in sys.argv[3:]:
    if a.startswith("set:"):
        k, v = a[4:].split("=", 1)
        t = type(getattr(cfg, k))
        over[k] = (v.lower() == "true") if t is bool else t(v)
cfg = replace(cfg, **over)
if over:
    print(f"overrides {over}", flush=True)
print(f"variant {vi}: {cfg.fit_variants[vi] if cfg.fit_variants else {}}", flush=True)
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
for spec in [a for a in sys.argv[3:] if not a.startswith(("variant=", "set:"))]:
    if spec == "best":
        m = min(D.matchings(), key=D.count_mismatch)
    else:
        th, pl = spec.split(";")
        m = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
    t = time.perf_counter()
    f = make_fit(D, m)
    f.fit(batches["fit"], log=lambda s: None)
    sel = [f.run(batches["select"], seed=q)[1] for q in (11, 12)]
    frames, positions = f.decode(batches["score"])
    pred = np.stack([state_to_array(decode(world, x, key)) for x in frames])
    r = score_predictions(world, group, pred, lang_truth(data, positions))
    print(f"{spec} {m}: count mismatch {D.count_mismatch(m):.5f}, selection {np.mean(sel):.4f}, "
          f"accuracy up to symmetry {r['modulo_symmetry']:.3f} ({time.perf_counter() - t:.0f}s)",
          flush=True)  # fmt: skip
    print("  components: " + ", ".join(f"{k} {v:.2f}" for k, v in r["components"].items()),
          flush=True)  # fmt: skip
