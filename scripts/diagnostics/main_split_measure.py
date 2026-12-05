"""Measure (decision 49): a real split step at a main world's size, frozen against capped.

Fits a pair (the rehearsal world: no hidden truth is read) with the frozen config up to the
split step, for the matching whose raw counts fit best (the screening's own ordering, no truth),
then runs that split step as frozen (all views, the config's orders) and as proposed for the
main worlds (``views`` commonest views, ``orders`` orders), timing each and scoring each result on
all the views and summaries. GPU.

    uv run python scripts/diagnostics/main_split_measure.py PAIR CONFIG [views] [orders] [capped]

``capped``: the capped split step only (the frozen one takes hours on the main state world).
``variants=A,B,...``: instead, only these split steps, each with the flash pass and tolerance
3e-5: a number keeps that many of the commonest views; ``s`` and a number draws that many by
their prior, without replacement, from a fixed seed (``split_views_sample``); ``full`` is
every view, with the flash pass and the frozen tolerance (a near-frozen reference: within 0.1
of frozen at main size, entry 125).
``matching=I``: fit the I-th matching by raw-count fit (default 0), for more split states.
"""

import itertools
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align import latent
from grounding.align.decipher import (
    DecipherConfig,
    GridDecipherer,
    make_batches,
    make_fit,
    sample,
    standardise,
)
from grounding.models.train import load_model
from grounding.runs.record import read_record

pair, cfg_path = Path(sys.argv[1]), Path(sys.argv[2])
cap = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 23000
orders = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 3
cfg = DecipherConfig.from_yaml(cfg_path)
at = cfg.split_at
cfg = replace(cfg, iterations=at, split_at=0)  # fit up to the split step, without it
D = GridDecipherer(pair, cfg, "cuda")
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, "cuda")
batches = make_batches(D.lang, eps["fit"], cfg, lm, "cuda")
standardise(batches)
del lm
mi = next((int(a[9:]) for a in sys.argv[3:] if a.startswith("matching=")), 0)
m = sorted(D.matchings(), key=D.count_mismatch)[mi]
f = make_fit(D, m)
t = time.perf_counter()
f.fit(batches, log=lambda s: None)
print(
    f"{pair}, matching {mi}: fitted to iteration {at} in {time.perf_counter() - t:.0f}s", flush=True
)
z = torch.cat([b.z[b.real] for b in batches])
views, prior = latent.prune(*D.unit_prior())
looks = [(j, u[1]) for j, u in enumerate(D.units.units) if u[0] == "looks"]
together = [(a, b) for (a, ta), (b, tb) in itertools.combinations(looks, 2) if ta == tb]
logp = torch.log(prior.clamp(min=1e-12))
print(
    f"  {len(z)} summaries, {len(views)} views; GPU memory in use "
    f"{torch.cuda.memory_allocated() / 2**30:.1f} GB",
    flush=True,
)


def split(vv, pp, n_orders, flash=False, tol=1e-5):
    latent.FLASH, latent.TOL = flash, tol
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t = time.perf_counter()
    lines = []
    out = latent.split_moves(
        z,
        vv,
        pp,
        f.gauss,
        weakest=cfg.split_weakest,
        rounds=cfg.split_rounds,
        together=together if cfg.split_together else None,
        orders=n_orders,
        log=lines.append,
    )
    torch.cuda.synchronize()
    s = time.perf_counter() - t
    latent.FLASH, latent.TOL = False, 1e-5
    full = latent._loglik(z, views, logp, out.gauss, 2048)[0]
    weak = next(x.strip() for x in lines if "weak facts" in x)
    print(
        f"  {len(vv)} views, {n_orders} orders{', flash' if flash else ''}, tolerance {tol:g}: "
        f"{s:.0f}s, peak GPU memory "
        f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB, score on all the data {full:.4f}; "
        f"{weak}",
        flush=True,
    )


spec = next((a[9:] for a in sys.argv[3:] if a.startswith("variants=")), None)
if spec:
    for v in spec.split(","):
        if v == "full":
            split(views, prior, orders, flash=True, tol=1e-5)
            continue
        n = int(v.lstrip("s"))
        if v.startswith("s"):
            gen = torch.Generator(device=prior.device).manual_seed(cfg.seed)
            keep = torch.sort(torch.multinomial(prior, n, replacement=False, generator=gen)).values
            print(
                f"  (sampled {n}: {float(prior[keep].sum()):.3f} of the frames' mass)", flush=True
            )
        else:
            keep = torch.arange(n, device=prior.device)
            print(f"  (commonest {n}: {float(prior[keep].sum()):.3f} of the mass)", flush=True)
        split(views[keep], prior[keep] / prior[keep].sum(), orders, flash=True, tol=3e-5)
    sys.exit()
vc, pc = views[:cap], prior[:cap] / prior[:cap].sum()
split(vc, pc, orders)
for tol in (1e-5, 3e-5, 1e-4):
    split(vc, pc, orders, flash=True, tol=tol)
if "capped" not in sys.argv[5:]:
    split(views, prior, cfg.split_orders, flash=True)
    split(views, prior, cfg.split_orders)
