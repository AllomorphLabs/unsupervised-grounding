"""Prototype (development pairs only; hidden/ only to score): assemble, then freeze.

The summary model is built by direct search on the method's own fit, from the facts several fits
learned and from rescaled versions of its own effects, then frozen while only the word tables
learn (experiment log, entry 127 draft: refitting the summary model to sampled paths drags a fit
away from the truth; the split step's objective disagrees with the method's; different seeds
learn different facts; the hunger effects are weak, not wrong, entry 102).

1. Donors: saved fit states (fit_trace.py checkpoints), plus ``extra`` short fits from new seeds
   (to iteration ``short``, no split step), each with word tables and a summary model.
2. Host: the donor whose model the method's fit prefers, with its own word tables.
3. Assembly, per group of unit facts (each thing's places; each thing's appearances; a thing's
   disappearance; each carrying pair): candidates are every donor's effects for the group and
   the host's own effects with their contrast scaled (x0.5, x1.5, x2, x3, and reversed for
   appearances and disappearance). The contrast is the effects' spread about their mean weighted by
   the frame stream's prior; the bias is adjusted so the expected summary under that prior is
   unchanged. Judged with common random numbers: every candidate screened on one fit batch, the
   best confirmed on two others, kept if the method's fit rises by more than ``threshold``.
4. Alternation: assembly, ``first`` tables-only iterations (summary model frozen), assembly
   again, then the remaining tables-only iterations (the last ``exact`` on exact-object paths).

Scores (accuracy up to symmetry on the score episodes; selection, the method's own fit on the
selection episodes) are printed at each stage. GPU.

    uv run python scripts/diagnostics/assemble.py PAIR CONFIG "things;places" STATE [STATE ...] \
        [variant=I] [extra=N] [short=N] [iterations=N] [first=N] [exact=N] [threshold=X]
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import (
    DecipherConfig,
    Gauss,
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

pair = Path(sys.argv[1])
cfg = DecipherConfig.from_yaml(Path(sys.argv[2]))
th, pl = sys.argv[3].split(";")
m = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
states = [Path(a) for a in sys.argv[4:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[4:] if "=" in a)
vi = int(opt.get("variant", 3))
n_extra, n_short = int(opt.get("extra", 2)), int(opt.get("short", 11))
n_it, n_first, n_exact = (
    int(opt.get(k, d)) for k, d in (("iterations", 8), ("first", 3), ("exact", 3))
)
thr = float(opt.get("threshold", 0.01))
if cfg.fit_variants:
    cfg = replace(cfg, **cfg.fit_variants[vi])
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
T0 = time.time()


def say(s):
    print(f"ASSEMBLE [{time.time() - T0:5.0f}s] {s}", flush=True)


def measure(f, label):
    sel = [f.run(batches["select"], seed=q)[1] for q in (11, 12)]
    frames, positions = f.decode(batches["score"])
    pred = np.stack([state_to_array(decode(world, x, key)) for x in frames])
    r = score_predictions(world, group, pred, lang_truth(data, positions))
    comp = " ".join(f"{k.split()[0][:5]}:{v:.2f}" for k, v in r["components"].items())
    say(f"{label}: selection {np.mean(sel):.4f}, accuracy {r['modulo_symmetry']:.3f}  {comp}")


def load(p):
    f = make_fit(D, m)
    f.__dict__.update(torch.load(p, map_location="cuda", weights_only=False)["state"])
    return f


fits, names = [load(p) for p in states], [f"{p.parent.name}/{p.stem}" for p in states]
short = replace(cfg, iterations=n_short, split_at=0, exact_objects_from=0)
for k in range(n_extra):
    seed = 2 + k
    D.cfg = replace(short, seed=seed)
    f = make_fit(D, m)
    f.fit(batches["fit"], log=lambda s: None)
    fits.append(f)
    names.append(f"short fit, seed {seed}")
    say(f"donor: short fit from seed {seed} done")
D.cfg = cfg

screen_b, confirm_b = batches["fit"][:1], batches["fit"][1:3]


def judge(f, g, bs) -> float:
    keep = f.gauss
    f.gauss = g
    try:
        return f.run(bs, seed=424242)[1]
    finally:
        f.gauss = keep


views, prior = D.unit_prior()
mphi = (prior[:, None] * Gauss.features(views.float(), D.pairs)).sum(0)  # expected features
groups: dict[str, list[int]] = {}
for j, u in enumerate(D.units.units):
    name = f"with {u[1]}-{u[2]}" if u[0] == "with" else f"{u[0]} {u[1]}"
    groups.setdefault(name, []).append(j)
say(f"groups: {groups}")


def rescaled(W, rows, s):
    """The group's contrast about its prior-weighted mean scaled by s."""
    w = mphi[rows]
    mean = (w @ W[rows]) / w.sum() if len(rows) > 1 else torch.zeros_like(W[0])
    out = W[rows].clone()
    return mean + s * (out - mean)


def with_rows(W, rows, new):
    W2 = W.clone()
    W2[rows] = new
    W2[-1] = W[-1] + mphi[rows] @ (W[rows] - new)  # the expected summary unchanged
    return W2


def assemble(host, label):
    W, A = host.gauss.Wb.clone(), host.gauss.A
    cur_s = judge(host, Gauss(W, A, D.pairs), screen_b)
    cur_c = judge(host, Gauss(W, A, D.pairs), confirm_b)
    kept = 0
    for name, rows in groups.items():
        r = torch.tensor(rows, device=W.device)
        cands = []
        for k, f in enumerate(fits):
            if not torch.equal(f.gauss.Wb[r], W[r]):
                cands.append((f"donor {k}", f.gauss.Wb[r]))
        scales = [0.5, 1.5, 2.0, 3.0]
        if name.split()[0] in ("looks", "gone"):
            scales.append(-1.0)
        cands += [(f"x{s:g}", rescaled(W, r, s)) for s in scales]
        scored = [
            (judge(host, Gauss(with_rows(W, r, new), A, D.pairs), screen_b), c, new)
            for c, new in cands
        ]
        s_best, c_best, new_best = max(scored, key=lambda x: x[0])
        if s_best <= cur_s + thr / 2:
            continue
        W2 = with_rows(W, r, new_best)
        c2 = judge(host, Gauss(W2, A, D.pairs), confirm_b)
        if c2 > cur_c + thr:
            say(
                f"{label}: {name} <- {c_best}: screen {cur_s:.4f} -> {s_best:.4f}, "
                f"confirm {cur_c:.4f} -> {c2:.4f}"
            )
            W, cur_s, cur_c, kept = W2, s_best, c2, kept + 1
    host.gauss = Gauss(W, A, D.pairs)
    say(f"{label}: {kept} groups changed")


def tables_only(host, its, start, exact_from):
    from grounding.align.objects import exact_paths

    for k in range(its):
        it = start + k
        paths, _ = host.run(batches["fit"], seed=it + 1000 * cfg.seed + 7)
        if it >= exact_from:
            paths = exact_paths(host, paths)
        g0 = host.gauss
        host.update(paths, it)
        host.gauss = g0
        del paths


own = [judge(f, f.gauss, confirm_b) for f in fits]
for nm, s in zip(names, own, strict=True):
    say(f"donor {nm}: method's fit {s:.4f}")
host = fits[int(np.argmax(own))]
measure(host, f"host ({names[int(np.argmax(own))]})")
assemble(host, "assembly 1")
measure(host, "after assembly 1")
start, exact_from = cfg.iterations, cfg.iterations + n_it - n_exact
tables_only(host, n_first, start, exact_from)
measure(host, f"after {n_first} tables-only iterations")
assemble(host, "assembly 2")
measure(host, "after assembly 2")
tables_only(host, n_it - n_first, start + n_first, exact_from)
measure(host, f"after {n_it} tables-only iterations in all")
