"""Probe (main-world cost): would a split step on fewer unit views or fewer summaries reach the
same summary model as the frozen one?

The split step's cost grows with the number of distinct unit views (the summary model's mixture),
about five times larger on the main worlds than on the pilot. From a saved before-split state (a
tuning pair's checkpoint), runs the frozen split step and reduced ones (the commonest views only,
renormalised; every second summary; both), then scores every result on the full views and
summaries, and compares the effect sizes of the weak facts. A method question for the next
freeze, not a speed option: the reduced steps don't give the same numbers. GPU.

    uv run python scripts/diagnostics/split_reduce_probe.py PAIR CHECKPOINT [view share ...]
        [sample] [nohalf] [flash] [tol=X ...]

``sample``: the views kept are drawn by their prior, without replacement, from a fixed seed (the
``split_views_sample`` option) rather than the commonest.
``nohalf``: skip the half-summary runs. ``flash``: the reduced runs' passes by ``latent_flash``
(the ``split_flash`` option). ``tol=X``: the reduced runs with EM's tolerance X (the
``split_tolerance`` option); several give a run each.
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
flags = {a for a in sys.argv[3:] if not a[0].isdigit() and not a.startswith("tol=")}
tols = [float(a[4:]) for a in sys.argv[3:] if a.startswith("tol=")] or [1e-5]
shares = [float(x) for x in sys.argv[3:] if x[0].isdigit()] or [0.25, 0.5]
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
together = [
    (a, b) for (a, ta), (b, tb) in __import__("itertools").combinations(looks, 2) if ta == tb
]
print(f"{ck.parent.name}: {len(z)} summaries, {len(views)} views", flush=True)


def split(zz, vv, pp):
    torch.cuda.synchronize()
    t = time.perf_counter()
    lines = []
    out = latent.split_moves(
        zz,
        vv,
        pp,
        start,
        weakest=cfg.split_weakest,
        rounds=cfg.split_rounds,
        together=together if cfg.split_together else None,
        orders=cfg.split_orders,
        log=lines.append,
    )
    torch.cuda.synchronize()
    return out, time.perf_counter() - t, lines


def full_score(g):
    logp = torch.log(prior.clamp(min=1e-12))
    return latent._loglik(z, views, logp, g, 2048)[0]


ref, tref, lines = split(z, views, prior)
weak = next(x for x in lines if "weak facts" in x)
dims = eval(weak.split(":")[1])
norms = lambda g: [round(float(g.Wb[j].norm()), 2) for j in dims]  # noqa: E731
print(f"  frozen: {tref:.0f}s, full score {full_score(ref.gauss):.4f}; {weak.strip()}; "
      f"effects {norms(ref.gauss)}", flush=True)  # fmt: skip
order = torch.argsort(prior, descending=True)
for share in shares:
    for halve in (False,) if "nohalf" in flags else (False, True):
        n = int(len(views) * share)
        if "sample" in flags and n < len(views):
            gen = torch.Generator(device=prior.device).manual_seed(0)
            keep = torch.sort(torch.multinomial(prior, n, replacement=False, generator=gen)).values
        else:
            keep = order[:n]
        vv, pp = views[keep], prior[keep] / prior[keep].sum()
        zz = z[::2] if halve else z
        for tol in tols:
            latent.FLASH, latent.TOL = "flash" in flags, tol
            try:
                out, t, _ = split(zz, vv, pp)
            finally:
                latent.FLASH, latent.TOL = False, 1e-5
            d = float((out.gauss.Wb - ref.gauss.Wb).norm() / ref.gauss.Wb.norm())
            print(
                f"  views {share:.2f}{' sampled' if 'sample' in flags else ''}"
                f"{' flash' if 'flash' in flags else ''}"
                f"{', half the summaries' if halve else ''}"
                f"{f', tolerance {tol:g}' if len(tols) > 1 or tol != 1e-5 else ''}: {t:.0f}s "
                f"({tref / t:.1f}x), full score {full_score(out.gauss):.4f}, effects "
                f"{norms(out.gauss)}, change from frozen {d:.3f}",
                flush=True,
            )
