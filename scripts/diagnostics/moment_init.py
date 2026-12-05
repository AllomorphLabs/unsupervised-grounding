"""Prototype (development pairs only; nothing here reads hidden/): a summary model from moments.

If each sentence's summary is z = W' phi + noise, with phi the unit view of the world state it
describes, then the summaries' covariances across sentences k apart within an episode satisfy

    C_k = W' M_k W    (k >= 1)

where M_k is the same lagged covariance of the unit views, which the frame stream gives on its
own: its episodes are read as sentence sequences, each sentence staying on its frame with the
decipherer's stay probability q or moving to the next (as the decipherer models sentences). The
noise drops out for k >= 1. W is found by gradient descent on the relative misfit summed over
lags 1..L, from several random starts, keeping the best; the bias puts the mean right, and the
noise is C_0 - W' M_0 W (made positive). No pairing, no words, no hidden states: it is
identifiable only up to transformations that preserve every M_k, such as the world's symmetries.

Saves {"gauss": Gauss} for hmm_em.py to start from. GPU.

    uv run python scripts/diagnostics/moment_init.py PAIR CONFIG OUT [lags=L] [starts=S]
        [steps=N]
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import (
    DecipherConfig,
    Gauss,
    GridDecipherer,
    make_batches,
    sample,
    standardise,
)
from grounding.data.load import load_obs
from grounding.models.train import load_model
from grounding.runs.record import read_record

pair, out = Path(sys.argv[1]), Path(sys.argv[3])
cfg = DecipherConfig.from_yaml(Path(sys.argv[2]))
opt = dict(a.split("=", 1) for a in sys.argv[4:] if "=" in a)
L, n_starts, n_steps = (
    int(opt.get(k, d)) for k, d in (("lags", 3), ("starts", 16), ("steps", 3000))
)
dev = "cuda"
t0 = time.time()


def say(s):
    print(f"MOMENTS [{time.time() - t0:5.0f}s] {s}", flush=True)


D = GridDecipherer(pair, cfg, dev)
data = pair / "data"
eps = sample(D.lang, read_record(data).seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, dev)
batches = make_batches(D.lang, eps["fit"], cfg, lm, dev)
standardise(batches)
del lm
q = float(D.q)

# --- the summaries' lagged covariances, within episodes ----------------------------------------
Z_all = torch.cat([b.z[b.real] for b in batches])
zbar = Z_all.mean(0)
Dz = Z_all.shape[1]
C = [torch.zeros(Dz, Dz, device=dev) for _ in range(L + 1)]
nC = [0] * (L + 1)
for b in batches:
    Z = b.z - zbar  # Tm x Be x Dz
    for k in range(L + 1):
        both = b.real[k:] & b.real[: b.real.shape[0] - k]
        x, y = Z[: Z.shape[0] - k][both], Z[k:][both]
        C[k] += x.T @ y
        nC[k] += len(x)
C = [c / n for c, n in zip(C, nC, strict=True)]
C = [(c + c.T) / 2 for c in C]  # (symmetric part)

# --- the unit views' lagged covariances, the frame stream read as sentences -------------------
obs = load_obs(data)
starts = np.append(obs.episode_start, len(obs.frames))
ep_held = obs.held_out
rng = np.random.default_rng(0)
seqs = []
for e in range(len(obs.episode_start)):
    if ep_held[e]:
        continue
    n = starts[e + 1] - starts[e]
    # sentence -> frame: advance with probability 1 - q, until the episode's frames run out
    adv = rng.random(4 * n) > q
    idx = np.minimum(np.cumsum(np.concatenate([[0], adv[:-1]])), n - 1)
    idx = idx[: int(np.searchsorted(idx, n - 1, side="right"))]
    seqs.append(starts[e] + idx)
    if len(seqs) >= 4000:
        break
phi_all = []
for s in seqs:
    v = D.view(torch.tensor(obs.frames[s], dtype=torch.float32, device=dev))
    phi_all.append(v)
mu = torch.cat(phi_all).mean(0)
U = len(mu)
M = [torch.zeros(U, U, device=dev) for _ in range(L + 1)]
nM = [0] * (L + 1)
for v in phi_all:
    v = v - mu
    for k in range(L + 1):
        if len(v) > k:
            M[k] += v[: len(v) - k].T @ v[k:]
            nM[k] += len(v) - k
M = [m / n for m, n in zip(M, nM, strict=True)]
M = [(m + m.T) / 2 for m in M]
say(
    f"q {q:.3f}; summaries {len(Z_all)} (dims {Dz}); simulated sentence sequences {len(seqs)}; "
    f"lag-1 scale: summaries {float(C[1].norm()):.3f}, views {float(M[1].norm()):.3f}"
)

# --- W from the lagged covariances -------------------------------------------------------------
scale = [float(C[k].norm()) for k in range(L + 1)]


def misfit(W):
    return sum(((C[k] - W.T @ M[k] @ W).norm() / scale[k]) ** 2 for k in range(1, L + 1))


if "eval" in opt:
    # (diagnosis) the misfit of saved summary models, LABEL:PATH[@KEY],... : does the truth's fit
    # the moment equations as well as the best found?
    for item in opt["eval"].split(","):
        label, _, src = item.partition(":")
        path, _, key = src.partition("@")
        s_ = torch.load(path, map_location=dev, weights_only=False)
        s_ = s_[key] if key else s_.get("state", s_)
        We = s_["gauss"].Wb[:U]
        per = [float(((C[k] - We.T @ M[k] @ We).norm() / scale[k]) ** 2) for k in range(L + 1)]
        say(
            f"eval {label}: misfit {sum(per[1:]):.5f} (lags 0..{L}: "
            + " ".join(f"{p:.4f}" for p in per)
            + ")"
        )
    sys.exit(0)

best = None
for s in range(n_starts):
    gen = torch.Generator(device=dev).manual_seed(1000 + s)
    W = (torch.randn(U, Dz, device=dev, generator=gen) * 0.5).requires_grad_()
    opt_ = torch.optim.Adam([W], lr=0.02)
    for _ in range(n_steps):
        opt_.zero_grad()
        loss = misfit(W)
        loss.backward()
        opt_.step()
    f = float(misfit(W))
    say(f"start {s}: misfit {f:.5f}")
    if best is None or f < best[0]:
        best = (f, W.detach().clone())
W = best[1]
say(
    f"best misfit {best[0]:.5f}; lag-0 explained share "
    f"{float((W.T @ M[0] @ W).trace() / C[0].trace()):.3f}"
)
Wb = torch.cat([W, (zbar - mu @ W)[None]], 0)  # rows: units, then the bias
Sig = C[0] - W.T @ M[0] @ W
ev, evec = torch.linalg.eigh((Sig + Sig.T) / 2)
Sig = evec @ torch.diag(ev.clamp(min=1e-2)) @ evec.T
g = Gauss(Wb, torch.linalg.inv(torch.linalg.cholesky(Sig)).T, D.pairs)
out.parent.mkdir(parents=True, exist_ok=True)
torch.save({"gauss": g}, out)
say(f"saved {out}")
