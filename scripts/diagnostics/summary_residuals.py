"""Diagnostic (uses hidden/; development pairs only): is the summaries' noise independent across
sentences?

Every part of the decipherer treats each sentence's summary as the summary model's prediction
from the current world state plus noise independent of every other sentence's. Here, with the
true state behind each fit sentence and a saved summary model (the true-frame one), the residuals
r_t = z_t - mean(view_t) are measured: the share of their variance that is a constant per
episode, and their correlation between sentences 1, 2, 3 apart within an episode (pooled over
dimensions), with the same for the summaries themselves. GPU.

    uv run python scripts/diagnostics/summary_residuals.py PAIR RAW_PAIR CONFIG STATE[@KEY]
"""

import sys
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import (
    DecipherConfig,
    GridDecipherer,
    make_batches,
    sample,
    standardise,
)
from grounding.align.units import canonical_frames, find_units
from grounding.analysis.labels import load_key
from grounding.analysis.score import _world_spec, lang_truth
from grounding.data.load import load_obs
from grounding.models.train import load_model
from grounding.render.grid.frames import EpisodeRenderer, GridKey
from grounding.runs.record import read_record
from grounding.sim.world import state_from_array
from grounding.sim.worlds import make_world

pair, raw = Path(sys.argv[1]), Path(sys.argv[2])
cfg = DecipherConfig.from_yaml(Path(sys.argv[3]))
path, _, key_ = sys.argv[4].partition("@")
dev = "cuda"
D = GridDecipherer(pair, cfg, dev)
data = pair / "data"
eps = sample(D.lang, read_record(data).seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, dev)
batches = make_batches(D.lang, eps["fit"], cfg, lm, dev)
standardise(batches)
del lm
s = torch.load(path, map_location=dev, weights_only=False)
g = (s[key_] if key_ else s.get("state", s))["gauss"]
key = GridKey.from_dict(load_key(data)["grid"])
world = make_world(**_world_spec(pair))
raw_units = find_units(load_obs(raw / "data"))
rng = np.random.default_rng(0)
R, Z, VV, BOW = [], [], [], []  # per episode: residuals, summaries (n x Dz), true views (n x U)
for bt in batches:
    Tm, Be = bt.real.shape
    for e in range(Be):
        n = int(bt.real[:, e].sum())
        truth = lang_truth(data, bt.ends[e][:n])
        pen = EpisodeRenderer(world, key, rng)
        fr = [pen.start(state_from_array(world, truth[0]))]
        fr += [pen.step(state_from_array(world, truth[t])) for t in range(1, n)]
        fr = canonical_frames(np.stack(fr), raw_units)
        v = D.view(torch.tensor(fr, dtype=torch.float32, device=dev))
        z = bt.z[:n, e]
        R.append(z - g.mean(v))
        Z.append(z)
        VV.append(v)
        # the sentence's words as a bag (pads, coded >= V, left out)
        tk = bt.tok[:n, e]  # n x J
        bow = torch.zeros(n, D.V, device=dev)
        okw = tk < D.V
        bow.scatter_add_(1, tk.clamp(max=D.V - 1), okw.float())
        BOW.append(bow)


def stats(X, label):
    allx = torch.cat(X)
    mu = allx.mean(0)
    tot = float(((allx - mu) ** 2).sum())
    within = float(sum(((x - x.mean(0)) ** 2).sum() for x in X))
    out = [
        f"{label}: variance per dimension {tot / len(allx) / allx.shape[1]:.4f}, "
        f"share constant per episode {1 - within / tot:.3f}"
    ]
    for k in (1, 2, 3):
        num = den = 0.0
        for x in X:
            if len(x) > k:
                a, b = x[:-k] - mu, x[k:] - mu
                num += float((a * b).sum())
                den += float(((a * a).sum() * (b * b).sum()).sqrt())
        out.append(f"lag {k} correlation {num / den:.3f}")
    print("RESID " + "; ".join(out), flush=True)


stats(Z, "summaries")
stats(R, "residuals")
# residuals with each episode's own mean removed: what is left after a per-episode offset
stats([r - r.mean(0) for r in R], "residuals less episode mean")
print(
    f"RESID residual share of the summaries' variance: "
    f"{float(torch.cat(R).var(0).sum() / torch.cat(Z).var(0).sum()):.3f}",
    flush=True,
)


# --- does the summary remember recent states? -------------------------------------------------
# Regress the summaries (fresh ridge fits) on the current view and, in addition, a running
# average of earlier views (speed lam: m_t = (1 - lam) m_{t-1} + lam v_t, the summary at t reads
# m_{t-1}), or on the previous views themselves. Explained share and the leftover's correlation.
def regress(feats, label):
    X = torch.cat(feats)
    X = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)
    Y = torch.cat(Z)
    W = torch.linalg.solve(X.T @ X + 1e-2 * torch.eye(X.shape[1], device=X.device), X.T @ Y)
    res, i = [], 0
    for f in feats:
        n = len(f)
        res.append(Y[i : i + n] - X[i : i + n] @ W)
        i += n
    share = float(torch.cat(res).var(0).sum() / Y.var(0).sum())
    print(f"RESID memory model {label}: explained {1 - share:.3f}", flush=True)
    stats(res, f"  leftover ({label})")


def running(v, lam):
    m = torch.empty_like(v)
    acc = v[0]
    for t in range(len(v)):
        m[t] = acc  # the average of views before t (the start view at t = 0)
        acc = (1 - lam) * acc + lam * v[t]
    return m


regress(VV, "current view only")
for lam in (0.1, 0.3, 0.5):
    regress([torch.cat([v, running(v, lam)], 1) for v in VV], f"current + running average {lam}")
regress(
    [
        torch.cat([v, torch.cat([v[:1], v[:-1]]), torch.cat([v[:1], v[:1], v[:-2]])[: len(v)]], 1)
        for v in VV
    ],
    "current + previous two views",
)


# --- what else does the summary carry? (all observed, except the state) -----------------------
def prev(x, k):
    return torch.cat([torch.zeros_like(x[:k]), x[: len(x) - k]])[: len(x)]


def position(n):
    t = torch.arange(n, device=dev, dtype=torch.float32)[:, None]
    return torch.cat([t / 50, (t / 50) ** 2, (t == 0).float()], 1)


pairs = torch.combinations(torch.arange(VV[0].shape[1], device=dev), 2).T
regress([torch.cat([v, v[:, pairs[0]] * v[:, pairs[1]]], 1) for v in VV], "state + pairs of facts")
regress(BOW, "this sentence's words only")
regress(
    [torch.cat([v, b], 1) for v, b in zip(VV, BOW, strict=True)], "state + this sentence's words"
)
regress(
    [
        torch.cat([v, b, prev(b, 1), prev(b, 2), prev(b, 3)], 1)
        for v, b in zip(VV, BOW, strict=True)
    ],
    "state + words of this and the 3 sentences before",
)
regress(
    [torch.cat([b, prev(b, 1), prev(b, 2), prev(b, 3)], 1) for b in BOW],
    "words of this and the 3 sentences before (no state)",
)
regress(
    [
        torch.cat([v, b, prev(b, 1), prev(b, 2), prev(b, 3), position(len(v))], 1)
        for v, b in zip(VV, BOW, strict=True)
    ],
    "state + words (4 sentences) + position",
)
