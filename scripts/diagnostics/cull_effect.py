"""Check (culling at e^-C): how far from the exact split step does culling every term below
e^-C of its row's largest move the results?

From a saved before-split state: one log-likelihood pass (total, the responsibilities' sums and
their weighted sums), exact against culled (terms with t - max(t) < -C dropped: their
exponentials set to exactly zero), reporting the largest relative differences; then a whole split
step with each, comparing the weak facts placed, the final likelihood and the summary model. The
culled pass here is a plain PyTorch version for measuring its effect, not for speed. GPU.

    uv run python scripts/diagnostics/cull_effect.py PAIR CHECKPOINT [C]
"""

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
C = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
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
g0 = saved["state"]["gauss"]
exact_loglik = latent._loglik


def culled(z, views, logp, g, chunk, temp=1.0):
    if temp != 1.0:
        return exact_loglik(z, views, logp, g, chunk, temp)
    M = g.mean(views)
    MA = M @ g.A
    m2h = 0.5 * (MA * MA).sum(1)
    total = torch.zeros((), dtype=torch.float64, device=z.device)
    R_sum = torch.zeros(len(views), device=z.device)
    RZ = torch.zeros(len(views), z.shape[1], device=z.device)
    for i in range(0, len(z), chunk):
        zc = z[i : i + chunk]
        ZA = zc @ g.A
        t = logp[None] - ((0.5 * (ZA * ZA).sum(1, keepdim=True) - ZA @ MA.T) + m2h[None])
        m = t.amax(1, keepdim=True)
        t = torch.where(t - m < -C, torch.full_like(t, -torch.inf), t)
        ll = torch.logsumexp(t + g.norm, 1)
        total = total + ll.sum().double()
        r = torch.exp(t - torch.logsumexp(t, 1, keepdim=True))
        R_sum += r.sum(0)
        RZ += r.T @ zc
    return float(total) / len(z), R_sum, RZ


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))


logp = torch.log(prior.clamp(min=1e-12))
e, c = exact_loglik(z, views, logp, g0, 2048), culled(z, views, logp, g0, 2048)
print(
    f"{ck.parent.name}, cut e^-{C:g}: one pass: total {e[0]:.10f} vs {c[0]:.10f} "
    f"(diff {abs(e[0] - c[0]):.2e}); R_sum max rel diff {rel(c[1], e[1]):.2e}; "
    f"RZ max rel diff {rel(c[2], e[2]):.2e}",
    flush=True,
)


def split():
    lines = []
    t = time.perf_counter()
    out = latent.split_moves(
        z,
        views,
        prior,
        g0,
        weakest=cfg.split_weakest,
        rounds=cfg.split_rounds,
        orders=cfg.split_orders,
        log=lines.append,
    )
    return out, [x.strip() for x in lines if "fact" in x or "best" in x], time.perf_counter() - t


a, la, ta = split()
latent._loglik = culled
b, lb, tb = split()
latent._loglik = exact_loglik
print(f"  split step exact: {a.loglik:.6f} ({ta:.0f}s); culled: {b.loglik:.6f} ({tb:.0f}s)")
print(f"  same decisions: {la == lb}; summary model max rel diff {rel(b.gauss.Wb, a.gauss.Wb):.2e}")
if la != lb:
    for x, y in zip(la, lb, strict=False):
        print(f"    {x:45s} | {y}")
