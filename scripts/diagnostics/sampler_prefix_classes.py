"""Measure (decision 32): how many of the sampler's rows are really distinct, value by value?

The sampler draws each next frame value by value; a row's hidden units and logit at value ``v``
depend only on its context and the values it drew before ``v``. Rows with the same context (a
particle's candidates, and copies of one particle after resampling) and the same values so far
compute the same numbers; only their uniform draws differ. This runs one filter pass on grid pair
1's fit (as ``filter_profile.py``), records every sampler call's contexts and frames, and reports,
averaged over values, the share of rows that are distinct (context, prefix) states, and the share
of distinct whole frames. No timing; it can run beside other GPU work.

    uv run python scripts/diagnostics/sampler_prefix_classes.py [episodes]
"""

import json
import sys
from dataclasses import replace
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
episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 64
pair = R / "runs/pilot-grid-facts/pair-001"
cfg = DecipherConfig.from_yaml(R / "configs/tuning/one-variant-edits.yaml")
cfg = replace(cfg, train_episodes=episodes)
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

stats = []
orig = D.fm.sample_next


def spy(h, generator=None, repeat=1, live=None):
    X = orig(h, generator, repeat=repeat, live=live)
    with torch.no_grad():
        _, g = torch.unique(h, dim=0, return_inverse=True)  # distinct contexts
        rows = g.repeat_interleave(repeat, 0)
        if live is not None:  # rows whose frames are used
            keep = live.repeat_interleave(repeat, 0)
            rows, Xk = rows[keep], X[keep]
        else:
            Xk = X
        n = len(rows)
        if n == 0:
            return X
        cls = rows.clone()
        counts = []
        for v in range(X.shape[1]):
            counts.append(len(torch.unique(cls)))
            _, cls = torch.unique(
                torch.stack([cls, Xk[:, v].long()], 1), dim=0, return_inverse=True
            )
        frames = len(torch.unique(torch.cat([rows[:, None].float(), Xk], 1), dim=0))
        stats.append((n, len(torch.unique(rows)), sum(counts) / len(counts), frames))
    return X


D.fm.sample_next = spy
f.run(batches, seed=7)
n = sum(s[0] for s in stats)
print(f"{len(stats)} sampler calls, {n} live rows in all")
print(f"distinct contexts: {100 * sum(s[1] for s in stats) / n:.1f}% of rows")
share = 100 * sum(s[2] for s in stats) / n
print(f"distinct (context, prefix) states, averaged over values: {share:.1f}%")
print(f"distinct (context, whole frame): {100 * sum(s[3] for s in stats) / n:.1f}%")
