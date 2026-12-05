"""Trace (split step cost): where does a split step's time go, and what do fewer orders save?

From a saved before-split state, runs the split step with 3 orders and with 2 (the rest as the
checkpoint's config), timing every summary-model fit (``fit_latent``): the first fit from the
start, then each trial, with its EM iterations. Reports the first fit's share, the trials run, the
EM iterations per trial, and each run's final likelihood and weak facts placed. GPU.

    uv run python scripts/diagnostics/split_trace.py PAIR CHECKPOINT
"""

import itertools
import sys
import time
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
start = saved["state"]["gauss"]
looks = [(j, u[1]) for j, u in enumerate(D.units.units) if u[0] == "looks"]
together = [(a, b) for (a, ta), (b, tb) in itertools.combinations(looks, 2) if ta == tb]
fit0 = latent.fit_latent
calls = []


def traced(*a, **k):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fit0(*a, **k)
    torch.cuda.synchronize()
    calls.append((time.perf_counter() - t, out.iterations))
    return out


latent.fit_latent = traced
print(f"{ck.parent.name}: {len(z)} summaries, {len(views)} views", flush=True)
for orders in (3, 2):
    calls.clear()
    lines = []
    t = time.perf_counter()
    out = latent.split_moves(
        z,
        views,
        prior,
        start,
        weakest=cfg.split_weakest,
        rounds=cfg.split_rounds,
        together=together if cfg.split_together else None,
        orders=orders,
        log=lines.append,
    )
    total = time.perf_counter() - t
    first, trials = calls[0], calls[1:]
    its = sorted(n for _, n in trials)
    tt = sum(s for s, _ in trials)
    print(
        f"  {orders} orders: {total:.0f}s; first fit {first[0]:.1f}s ({first[1]} iterations, "
        f"{first[0] / total:.0%}); {len(trials)} trials run, {tt:.0f}s ({tt / total:.0%}), "
        f"{tt / max(1, len(trials)):.2f}s each; EM iterations a trial median "
        f"{its[len(its) // 2] if its else 0}, max {its[-1] if its else 0}; "
        f"final {out.loglik:.4f}",
        flush=True,
    )
    print("    " + "; ".join(x.strip() for x in lines if "weak facts" in x or "best over" in x))
