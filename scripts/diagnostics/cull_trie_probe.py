"""Probe (culling, option A, in the units' basis): what share of the split step's summary x view
work survives culling with bounds built from the views' own units?

A term is t = logp_k - 0.5 |za|^2 + za.ma_k - 0.5 |ma_k|^2, and with linear features a view's
whitened mean is ma_k = b + sum of w_u over its units that are on, so za.ma_k = za.b + the sum of
c_u = za.w_u over those units. Views are grouped by their values of the first d units (ordered by
|w_u|, largest first). Within a group those units are fixed and the rest free, so for every view
in it t <= max logp - 0.5 |za|^2 + za.b + (fixed units' c_u) + (free units' positive c_u)
- 0.5 min |ma|^2. A group whose bound is below the row's maximum minus C holds only terms below
e^-C of the maximum. Reports the work left (views in surviving groups) at several depths d. GPU.

    uv run python scripts/diagnostics/cull_trie_probe.py PAIR CHECKPOINT [C]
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
g = saved["state"]["gauss"]
assert g.pairs is None, "linear features only"
logp = torch.log(prior.clamp(min=1e-12))
U = views.shape[1]
W = g.Wb[:U] @ g.A  # units' whitened effects
b = g.Wb[U] @ g.A
MA = g.mean(views) @ g.A
ma2 = (MA * MA).sum(1)
order = torch.argsort(W.norm(dim=1), descending=True)
V = views[:, order].round().long()
Wo = W[order]
K = len(views)
print(f"{ck.parent.name}: {len(z)} summaries, {K} views, {U} units, cut e^-{C:g}", flush=True)
for d in (8, 12, 16, 20, 24, U):
    d = min(d, U)
    key = (V[:, :d] * (2 ** torch.arange(d, device=V.device))).sum(1)
    uk, inv = torch.unique(key, return_inverse=True)
    ng = len(uk)
    gmax = torch.full((ng,), -torch.inf, device=V.device).scatter_reduce(0, inv, logp, "amax")
    gmin = torch.full((ng,), torch.inf, device=V.device).scatter_reduce(0, inv, ma2, "amin")
    gsize = torch.bincount(inv, minlength=ng).float()
    gbits = torch.zeros(ng, d, device=V.device).index_copy_(0, inv, V[:, :d].float())
    work = need = tiled = tiled_sorted = 0.0
    for i in range(0, len(z), 2048):
        ZA = z[i : i + 2048] @ g.A
        za2 = 0.5 * (ZA * ZA).sum(1)
        t = logp[None] - za2[:, None] + ZA @ MA.T - 0.5 * ma2[None]
        m = t.amax(1)
        need += float((t >= m[:, None] - C).sum())
        c = ZA @ Wo.T  # rows x units
        free = c[:, d:].clamp(min=0).sum(1)
        bound = (
            (gmax[None] - 0.5 * gmin[None]) + (c[:, :d] @ gbits.T) + (ZA @ b - za2 + free)[:, None]
        )
        keep = bound >= (m - C)[:, None]
        work += float((keep.float() * gsize[None]).sum())
        # tiles of 64 summaries share one list of groups: the union of theirs
        for tag, ks in (("plain", keep), ("sorted", keep[torch.argsort(t.argmax(1))])):
            n = len(ks) // 64 * 64
            un = ks[:n].reshape(-1, 64, ng).any(1).float() @ gsize * 64
            rest = ks[n:].any(0).float() @ gsize * (len(ks) - n) if n < len(ks) else 0.0
            v = float(un.sum()) + float(rest)
            if tag == "plain":
                tiled += v
            else:
                tiled_sorted += v
    tot = len(z) * K
    print(f"  depth {d:2d} ({ng} groups): work left {work / tot:.2%}, in tiles of 64 summaries "
          f"{tiled / tot:.2%}, sorted first {tiled_sorted / tot:.2%} (matters {need / tot:.2%})",
          flush=True)  # fmt: skip
