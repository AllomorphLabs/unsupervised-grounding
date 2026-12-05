"""Probe (culling, option A, tiled): what share of the split step's summary x view work survives
tiled culling with bounding spheres?

Each term is t = logp_k - 0.5 |za - ma_k|^2 (za, ma_k: a summary and a view's mean in the whitened
space). Views are grouped into clusters (k-means on ma, a few iterations), each with a centre, a
radius and its largest logp; summaries into tiles of 64 (k-means within each chunk). For a tile
and a cluster, the largest any term can be is bounded by logp_max - 0.5 max(0, d - r_c - r_t)^2,
with d the distance between the centres and r_t the tile's radius; if that bound is below the
smallest row maximum in the tile minus C, every term there is below e^-C of its row's maximum
and the pair is skipped. Reports the share of terms in surviving pairs (the work left), against
the share that really matters. GPU; a minute or two.

    uv run python scripts/diagnostics/cull_tiles_probe.py PAIR CHECKPOINT [C] [views per cluster]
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
per = int(sys.argv[4]) if len(sys.argv) > 4 else 64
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
MA = g.mean(views) @ g.A
K = len(MA)


def kmeans(x, k, iters=8, seed=0):
    gen = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randperm(len(x), generator=gen, device=x.device)[:k]].clone()
    for _ in range(iters):
        lab = torch.cdist(x, c).argmin(1)
        n = torch.bincount(lab, minlength=k).float()
        new = torch.zeros_like(c).index_add_(0, lab, x) / n.clamp(min=1)[:, None]
        c = torch.where(n[:, None] > 0, new, c)
    return torch.cdist(x, c).argmin(1), c


nc = max(1, K // per)
lab, cen = kmeans(MA, nc)
rad = torch.zeros(nc, device=MA.device).scatter_reduce(0, lab, (MA - cen[lab]).norm(dim=1), "amax")
lmax = torch.full((nc,), -torch.inf, device=MA.device).scatter_reduce(0, lab, logp, "amax")
size = torch.bincount(lab, minlength=nc).float()
work, need, total = 0.0, 0.0, 0.0
for i in range(0, len(z), 2048):
    ZA = z[i : i + 2048] @ g.A
    t = logp[None] - 0.5 * torch.cdist(ZA, MA) ** 2
    m = t.amax(1)
    need += float((t >= m[:, None] - C).sum())
    nt = max(1, len(ZA) // 64)
    tl, tc = kmeans(ZA, nt, seed=i)
    trad = torch.zeros(nt, device=ZA.device).scatter_reduce(
        0, tl, (ZA - tc[tl]).norm(dim=1), "amax"
    )
    tmin = torch.full((nt,), torch.inf, device=ZA.device).scatter_reduce(0, tl, m, "amin")
    d = torch.cdist(tc, cen)  # tiles x clusters
    gap = (d - rad[None] - trad[:, None]).clamp(min=0)
    keep = (lmax[None] - 0.5 * gap**2) >= (tmin[:, None] - C)
    rows = torch.bincount(tl, minlength=nt).float()
    work += float((keep.float() * rows[:, None] * size[None]).sum())
    total += len(ZA) * K
print(f"{ck.parent.name}: {len(z)} summaries, {K} views, {nc} clusters, cut e^-{C:g}")
print(f"  terms that matter: {need / total:.2%}; work left after tiled culling: {work / total:.2%}")
