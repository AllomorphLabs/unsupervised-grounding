"""Measure (decision 32): how many of the filter's particles are exact copies of one another?

After each resampling, particles drawn from the same parent share their whole history, and so
their context, their current frame and every per-particle number the filter computes from them.
If copies are common, that work could be done once per distinct particle. This runs one filter
pass on grid pair 1's fit (a tuning pair, after iteration 8, as ``filter_exact.py``) with a hook
that, at every step, counts distinct (episode, history) particles among the live ones, and reports
the share distinct over the pass. CPU-side counting; GPU for the pass.

    uv run python scripts/diagnostics/particle_duplicates.py
"""

import json
from pathlib import Path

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
from grounding.models.train import load_model
from grounding.runs.record import read_record

R = Path(__file__).resolve().parents[2]
pair = R / "runs/pilot-grid-facts/pair-001"
cfg = DecipherConfig.from_yaml(R / "configs/tuning/one-variant-edits.yaml")
D = GridDecipherer(pair, cfg, "cuda")
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, "cuda")
batches = make_batches(D.lang, eps["fit"], cfg, lm, "cuda")
standardise(batches)
del lm
summary = json.loads((pair / "align/decipher-split/summary.json").read_text())
mt = summary["finalists"][1]["matching"]
f = make_fit(D, GridMatching(tuple(mt["things"]), tuple(mt["places"])))
ck = pair / "align/decipher-split/checkpoints/one-variant-edits-1-0/iteration-08.pt"
f.__dict__.update(torch.load(ck, map_location="cuda", weights_only=False)["state"])

# Count at each call of the emissions for staying (once per step): its rows are the particles.
counts = {"steps": 0, "live": 0, "distinct": 0, "current_distinct": 0}
N = cfg.particles
orig = f.emit_words


def hooked(tok, prev, cur, moved, actw, views=None, rows=None, focus=None):
    # The call for staying is the one with no actor word anywhere.
    if rows is not None and bool((actw == D.V).all()):
        # rows: each particle's episode. Distinct (episode, current frame, previous frame).
        key = torch.cat([rows[:, None].float(), cur, prev], 1)
        uniq = torch.unique(key, dim=0).shape[0]
        uniq_cur = torch.unique(torch.cat([rows[:, None].float(), cur], 1), dim=0).shape[0]
        counts["steps"] += 1
        counts["live"] += len(cur)
        counts["distinct"] += uniq
        counts["current_distinct"] += uniq_cur
    return orig(tok, prev, cur, moved, actw, views=views, rows=rows, focus=focus)


f.emit_words = hooked
with torch.no_grad():
    f.run(batches, seed=7)
s = counts
print(f"{s['steps']} steps, {s['live'] // max(1, s['steps'])} particles a step")
print(f"distinct (episode, previous, current frame): {s['distinct'] / s['live']:.1%} of particles")
print(f"distinct (episode, current frame): {s['current_distinct'] / s['live']:.1%} of particles")
