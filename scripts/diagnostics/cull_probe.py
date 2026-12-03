"""Probe (culling, option A): in a real split step, how many summary x view terms come out as an
exact float32 zero, so that skipping them would leave every sum and maximum bit for bit the same?

From a saved before-split state (summaries, views, summary model), computes each row's log terms
t (as the split step does: logp - ((hsq - X) + m2h)) chunk by chunk, and counts, per summary,
the views whose t lies so far below the row's maximum that every exponential the step takes of
it underflows to 0 (expf(x) == 0 for x below about -103.97; the step's exponentials are of
t - max and t - logsumexp, and the log-sum-exp is at least the maximum). Also counts a stricter
cut, and how the share of views that matter is spread over summaries. GPU.

    uv run python scripts/diagnostics/cull_probe.py PAIR CHECKPOINT
"""

import sys
from pathlib import Path

import torch

from grounding.align import latent
from grounding.align.decipher import (
    DecipherConfig,
    GridDecipherer,
    make_batches,
    sample,
    standardise,
)
from grounding.models.train import load_model
from grounding.runs.record import read_record

pair, ck = Path(sys.argv[1]), Path(sys.argv[2])
saved = torch.load(ck, map_location="cuda", weights_only=False)
fields = DecipherConfig.__dataclass_fields__
cfg = DecipherConfig(**{k: v for k, v in saved["config"].items() if k in fields})
D = GridDecipherer(pair, cfg, "cuda")
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, "cuda")
batches = make_batches(D.lang, eps["fit"], cfg, lm, "cuda")
standardise(batches)
del lm
z = torch.cat([b.z[b.real] for b in batches])
views, prior = latent.prune(*D.unit_prior())
g = saved["state"]["gauss"]
logp = torch.log(prior.clamp(min=1e-12))
M = g.mean(views)
MA = M @ g.A
m2h = 0.5 * (MA * MA).sum(1)
# the smallest float32 x with expf(x) > 0 is about -103.97; cut a little above it for safety
cuts = {"exact zero (t - max < -104)": -104.0, "e^-30 (t - max < -30)": -30.0}
need = {k: [] for k in cuts}
for i in range(0, len(z), 2048):
    ZA = z[i : i + 2048] @ g.A
    hsq = 0.5 * (ZA * ZA).sum(1, keepdim=True)
    t = logp[None] - ((hsq - ZA @ MA.T) + m2h[None])
    d = t - t.amax(1, keepdim=True)
    for k, c in cuts.items():
        need[k].append((d >= c).sum(1).float())
K = len(views)
print(f"{ck.parent.name}: {len(z)} summaries, {K} views")
for k in cuts:
    n = torch.cat(need[k])
    q = torch.quantile(n, torch.tensor([0.5, 0.9, 0.99, 1.0], device=n.device))
    print(
        f"  views that matter, {k}: mean {n.mean() / K:.2%} of views; per summary median "
        f"{int(q[0])}, 90% {int(q[1])}, 99% {int(q[2])}, max {int(q[3])}"
    )
