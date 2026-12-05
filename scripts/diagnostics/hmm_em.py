"""Prototype (development pairs only; hidden/ used only to score): decipher the summaries
against the world's dynamics.

A hidden Markov model over unit views: transitions counted from the frame stream's own episodes
(each sentence stays with the decipherer's stay probability q or takes one counted step), starts
from the frame stream's episode starts, and each sentence's summary Gaussian around a linear
function of the view (the summary model, ``Gauss``). EM with exact forward-backward over all
views: the E-step's view probabilities, the M-step a weighted ridge regression of the summaries
on the views' features. No words, no matching, no particles, no pairing.

Scored after every iteration against the true view behind each sentence (diagnosis only):
exact view accuracy, each thing's place, and the same under the best relabelling of things of
one kind and of places (a start from nothing may converge on a mirror image of the truth).

    uv run python scripts/diagnostics/hmm_em.py PAIR RAW_PAIR CONFIG START [iterations=N]
        [kappa=X] [chunk=B]

START: blank (bias at the summaries' mean, small random effects, seeded), or STATE[@KEY] (a
saved fit state's summary model, as hmm_score.py).
"""

import itertools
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
start = sys.argv[4]
opt = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a)
n_it, kappa, chunk = (
    int(opt.get("iterations", 10)),
    float(opt.get("kappa", 1.0)),
    int(opt.get("chunk", 16)),
)
dev = "cuda"
t0 = time.time()


def say(s):
    print(f"HMMEM [{time.time() - t0:5.0f}s] {s}", flush=True)


D = GridDecipherer(pair, cfg, dev)
data = pair / "data"
eps = sample(D.lang, read_record(data).seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, dev)
batches = make_batches(D.lang, eps["fit"], cfg, lm, dev)
standardise(batches)
del lm

# --- the frame stream's chain over unit views (as hmm_score.py, all views) ----------------------
obs = load_obs(data)
U = D.U
bits = 2 ** torch.arange(U, device=dev, dtype=torch.int64)
codes = []
for i in range(0, len(obs.frames), 65536):
    v = D.view(torch.tensor(obs.frames[i : i + 65536], dtype=torch.float32, device=dev))
    codes.append((v.round().long() * bits).sum(1))
codes = torch.cat(codes)
ep = torch.tensor(np.searchsorted(obs.episode_start, np.arange(len(obs.frames)), side="right") - 1,
                  device=dev)  # fmt: skip
train = ~torch.tensor(obs.held_out, device=dev)[ep]
uniq, inv, cnt = torch.unique(codes[train], return_inverse=True, return_counts=True)
K = len(uniq)
state = torch.full((len(codes),), -1, dtype=torch.long, device=dev)
state[train] = inv
views = ((uniq[:, None] // bits) % 2).float()  # K x U
same_ep = ep[1:] == ep[:-1]
a, b = state[:-1], state[1:]
ok = same_ep & (a >= 0) & (b >= 0)
pr = torch.stack([a[ok], b[ok]])
T = torch.sparse_coo_tensor(pr, torch.ones(pr.shape[1], device=dev), (K, K)).coalesce()
row = torch.zeros(K, device=dev).index_add_(0, T.indices()[0], T.values())
lonely = row == 0
q = float(D.q)
ind = torch.cat([T.indices(), torch.arange(K, device=dev).repeat(2, 1)], 1)
val = torch.cat([(1 - q) * T.values() / row[T.indices()[0]], torch.where(lonely, 1.0, q)])
Tq = torch.sparse_coo_tensor(ind, val, (K, K)).coalesce()
Tq_csr, TqT_csr = Tq.to_sparse_csr(), Tq.t().coalesce().to_sparse_csr()
est = torch.tensor(obs.episode_start, device=dev)
st = state[est][(state[est] >= 0) & train[est]]
log_pi0 = torch.log(
    torch.zeros(K, device=dev).index_add_(0, st, torch.ones(len(st), device=dev)).clamp(min=1e-30)
    / len(st)
)
say(f"views {K}, transitions {T.values().numel()}, q {q:.3f}")

# --- the true view behind each fit sentence (diagnosis only) ------------------------------------
key = GridKey.from_dict(load_key(data)["grid"])
world = make_world(**_world_spec(pair))
raw_units = find_units(load_obs(raw / "data"))
rng = np.random.default_rng(0)
code_to_k = {int(c): i for i, c in enumerate(uniq.tolist())}
true_k = []  # per batch: Tm x Be, -1 where unknown or padding
for bt in batches:
    Tm, Be = bt.real.shape
    tk = torch.full((Tm, Be), -1, dtype=torch.long, device=dev)
    for e in range(Be):
        n = int(bt.real[:, e].sum())
        truth = lang_truth(data, bt.ends[e][:n])
        pen = EpisodeRenderer(world, key, rng)
        fr = [pen.start(state_from_array(world, truth[0]))]
        fr += [pen.step(state_from_array(world, truth[t])) for t in range(1, n)]
        fr = canonical_frames(np.stack(fr), raw_units)
        v = D.view(torch.tensor(fr, dtype=torch.float32, device=dev)).round().long()
        cs = (v * bits).sum(1).tolist()
        tk[:n, e] = torch.tensor([code_to_k.get(c, -1) for c in cs], device=dev)
    true_k.append(tk)
say(f"true views found for {sum(int((t >= 0).sum()) for t in true_k)} of "
    f"{sum(int(bt.real.sum()) for bt in batches)} sentences")  # fmt: skip

# relabellings of the unit view: things of one kind (same set of unit kinds) and places
units = D.units.units
kinds_of = {}
for u in units:
    if u[0] in ("at", "looks", "gone"):
        kinds_of.setdefault(u[1], set()).add(u[0])
    elif u[0] == "with":
        kinds_of.setdefault(u[1], set()).add("carries")
        kinds_of.setdefault(u[2], set()).add("carried")
things = sorted(kinds_of)
classes: dict[tuple, list[int]] = {}
for k in things:
    classes.setdefault(tuple(sorted(kinds_of[k])), []).append(k)
at_unit = {(u[1], u[2]): j for j, u in enumerate(units) if u[0] == "at"}
n_places = D.units.places


def place_of(V):  # K' x U views -> K' x things: each thing's place (-1 if none)
    out = torch.full((V.shape[0], len(things)), -1, dtype=torch.long, device=dev)
    for i, k in enumerate(things):
        for p in range(n_places):
            j = at_unit.get((k, p))
            if j is not None:
                out[:, i] = torch.where(V[:, j] > 0.5, p, out[:, i])
    return out


relabels = []
for tp in itertools.product(*[itertools.permutations(c) for c in classes.values()]):
    tmap = {}
    for c, perm in zip(classes.values(), tp, strict=True):
        tmap.update(dict(zip(c, perm, strict=True)))
    for pp in itertools.permutations(range(n_places)):
        relabels.append(([things.index(tmap[k]) for k in things], list(pp)))
say(f"thing classes {list(classes.values())}; {len(relabels)} relabellings checked")


# --- the summary model to start from ----------------------------------------------------------
# features=pairs: the summary model also reads every pair of facts (their products)
PAIRS = torch.triu_indices(U, U, 1, device=dev) if opt.get("features") == "pairs" else D.pairs


def features(V):
    return Gauss.features(V, PAIRS)


Z_all = torch.cat([bt.z[bt.real] for bt in batches])  # N x Dz
F = features(views[:1]).shape[1]
if start == "blank":
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)
    Wb = 0.01 * torch.randn(F, Z_all.shape[1], device=dev, generator=gen)
    Wb[-1] = Z_all.mean(0)
    Sig = torch.cov(Z_all.T) + 1e-3 * torch.eye(Z_all.shape[1], device=dev)
    g = Gauss(Wb, torch.linalg.inv(torch.linalg.cholesky(Sig)).T, PAIRS)
elif start == "truthfit":
    # (diagnosis) the summary model fitted by regression to the true views of the fit sentences
    rows, ys = [], []
    for bt, tk in zip(batches, true_k, strict=True):
        keep = bt.real & (tk >= 0)
        rows.append(tk[keep])
        ys.append(bt.z[keep])
    g = Gauss.fit(views[torch.cat(rows)], torch.cat(ys), pairs=PAIRS)
else:
    path, _, k_ = start.partition("@")
    s = torch.load(path, map_location=dev, weights_only=False)
    s = s[k_] if k_ else s.get("state", s)
    g = s["gauss"]
    if PAIRS is not None and g.pairs is None:  # a linear model: no effect for any pair yet
        n_p = PAIRS.shape[1]
        Wb = torch.cat([g.Wb[:-1], torch.zeros(n_p, g.Wb.shape[1], device=dev), g.Wb[-1:]])
        g = Gauss(Wb, g.A, PAIRS)
Phi = features(views)  # K x F
YtY = Z_all.T @ Z_all
N = len(Z_all)


@torch.no_grad()
def em_step(g, kappa):
    MA = Phi @ g.Wb @ g.A
    mq = 0.5 * (MA * MA).sum(1)
    S0 = torch.zeros(K, device=dev)
    SZ = torch.zeros(K, Z_all.shape[1], device=dev)
    ll, n_ok, right, places_ok, places_best, n_true = 0.0, 0, 0, 0.0, None, 0
    pred_all, true_all = [], []
    for bt, tk in zip(batches, true_k, strict=True):
        Tm, Be = bt.real.shape
        for e0 in range(0, Be, chunk):
            sl = slice(e0, min(Be, e0 + chunk))
            Z, real = bt.z[:, sl], bt.real[:, sl]
            B = real.shape[1]
            E = []
            for t in range(Tm):
                ZA = Z[t] @ g.A
                E.append(kappa * (ZA @ MA.T - mq[None] - 0.5 * (ZA * ZA).sum(1, keepdim=True)
                                  + g.norm))  # fmt: skip
            alphas = []
            alpha = None
            for t in range(Tm):
                if alpha is None:
                    a_ = E[t] + log_pi0[None]
                else:
                    mx = alpha.max(1, keepdim=True).values
                    prop = (TqT_csr @ torch.exp(alpha - mx).T).T
                    a_ = torch.log(prop.clamp(min=1e-38)) + mx + E[t]
                lse = torch.logsumexp(a_, 1, keepdim=True)
                a_ = a_ - lse
                ll += float((lse[:, 0] * real[t]).sum())
                alpha = a_ if alpha is None else torch.where(real[t][:, None], a_, alpha)
                alphas.append(alpha)
            beta = torch.zeros(B, K, device=dev)
            for t in range(Tm - 1, -1, -1):
                if t < Tm - 1:
                    x = E[t + 1] + beta
                    mx = x.max(1, keepdim=True).values
                    nb = torch.log((Tq_csr @ torch.exp(x - mx).T).T.clamp(min=1e-38)) + mx
                    nb = nb - nb.max(1, keepdim=True).values  # (scale is free)
                    beta = torch.where(real[t + 1][:, None], nb, torch.zeros_like(nb))
                lg = alphas[t] + beta
                gam = torch.softmax(lg, 1) * real[t][:, None]
                S0 += gam.sum(0)
                SZ += gam.T @ Z[t]
                tt = tk[t, sl]
                keep = real[t] & (tt >= 0)
                if keep.any():
                    pk = lg.argmax(1)[keep]
                    pred_all.append(pk)
                    true_all.append(tt[keep])
    pred, true = torch.cat(pred_all), torch.cat(true_all)
    acc = float((pred == true).float().mean())
    pp, tp_ = place_of(views[pred]), place_of(views[true])
    raw_places = (pp == tp_).float().mean(0)
    best = None
    for tperm, pperm in relabels:
        pm = torch.tensor(pperm + [-1], device=dev)  # (index -1 maps to -1)
        mapped = pm[pp[:, tperm]]
        s_ = float((mapped == tp_).float().mean())
        if best is None or s_ > best[0]:
            best = (s_, tperm, pperm)
    # M-step: weighted ridge regression of the summaries on the views' features
    XtX = Phi.T @ (S0[:, None] * Phi)
    XtY = Phi.T @ SZ
    Wb = torch.linalg.solve(XtX + 1e-2 * torch.eye(F, device=dev), XtY)
    RtR = YtY - Wb.T @ XtY - XtY.T @ Wb + Wb.T @ XtX @ Wb
    Sig = (RtR + RtR.T) / (2 * N) + 1e-3 * torch.eye(Z_all.shape[1], device=dev)
    g2 = Gauss(Wb, torch.linalg.inv(torch.linalg.cholesky(Sig)).T, PAIRS)
    return g2, ll / N, acc, raw_places, best


say(f"start: {start}")
k0, n_ann = float(opt.get("anneal", 1.0)), int(opt.get("anneal_its", max(1, n_it // 2)))
for it in range(n_it + 1):
    kap = kappa * (k0 + (1 - k0) * min(1.0, it / n_ann))
    g2, ll, acc, raw_places, best = em_step(g, kap)
    rp = " ".join(f"{v:.2f}" for v in raw_places.tolist())
    say(f"iteration {it} (kappa {kap:.3f}): loglik {ll:.4f}, view accuracy {acc:.3f}, places by thing [{rp}], "
        f"best relabelling {best[0]:.3f} (things {best[1]}, places {best[2]})")  # fmt: skip
    if it < n_it:
        g = g2


# --- moves: relabel one thing's places in the summary model, judged by the exact likelihood ---
@torch.no_grad()
def loglik(g) -> float:
    """The forward algorithm alone: mean log-likelihood per sentence (kappa 1)."""
    MA = Phi @ g.Wb @ g.A
    mq = 0.5 * (MA * MA).sum(1)
    ll = 0.0
    for bt in batches:
        Tm, Be = bt.real.shape
        for e0 in range(0, Be, 4 * chunk):
            sl = slice(e0, min(Be, e0 + 4 * chunk))
            Z, real = bt.z[:, sl], bt.real[:, sl]
            alpha = None
            for t in range(Tm):
                ZA = Z[t] @ g.A
                e = ZA @ MA.T - mq[None] - 0.5 * (ZA * ZA).sum(1, keepdim=True) + g.norm
                if alpha is None:
                    a_ = e + log_pi0[None]
                else:
                    mx = alpha.max(1, keepdim=True).values
                    prop = (TqT_csr @ torch.exp(alpha - mx).T).T
                    a_ = torch.log(prop.clamp(min=1e-38)) + mx + e
                lse = torch.logsumexp(a_, 1, keepdim=True)
                ll += float((lse[:, 0] * real[t]).sum())
                a_ = a_ - lse
                alpha = a_ if alpha is None else torch.where(real[t][:, None], a_, alpha)
    return ll / N


PI = None
if PAIRS is not None:
    PI = torch.full((U, U), -1, dtype=torch.long, device=dev)
    PI[PAIRS[0], PAIRS[1]] = torch.arange(PAIRS.shape[1], device=dev)
    PI[PAIRS[1], PAIRS[0]] = torch.arange(PAIRS.shape[1], device=dev)


def relabelled(g, k, sigma):
    """The summary model reading thing k's place p as place sigma[p]."""
    perm = torch.arange(U, device=dev)
    for p in range(n_places):
        a_, b_ = at_unit.get((k, p)), at_unit.get((k, sigma[p]))
        if a_ is not None and b_ is not None:
            perm[a_] = b_
    rows = [perm]
    if PAIRS is not None:
        rows.append(U + PI[perm[PAIRS[0]], perm[PAIRS[1]]])
    rows.append(torch.tensor([g.Wb.shape[0] - 1], device=dev))
    return Gauss(g.Wb[torch.cat(rows)], g.A, PAIRS)


n_moves, move_em = int(opt.get("moves", 0)), int(opt.get("move_em", 3))
for r in range(n_moves):
    cur = loglik(g)
    best_m = (cur, None, None)
    for k in things:
        for sigma in itertools.permutations(range(n_places)):
            if list(sigma) == list(range(n_places)):
                continue
            s_ = loglik(relabelled(g, k, list(sigma)))
            if s_ > best_m[0] + 0.01:
                best_m = (s_, k, sigma)
    if best_m[1] is None:
        say(f"moves round {r + 1}: no relabelling improves {cur:.4f}; stop")
        break
    say(f"moves round {r + 1}: thing {best_m[1]} places {best_m[2]}: {cur:.4f} -> {best_m[0]:.4f}")
    g = relabelled(g, best_m[1], list(best_m[2]))
    for j in range(move_em + 1):
        g2, ll, acc, raw_places, best = em_step(g, kappa)
        rp = " ".join(f"{v:.2f}" for v in raw_places.tolist())
        say(f"  after move, EM {j}: loglik {ll:.4f}, view accuracy {acc:.3f}, places [{rp}], "
            f"best relabelling {best[0]:.3f}")  # fmt: skip
        if j < move_em:
            g = g2
# --- keep some things' effects, restart the rest (reset=THINGS, resets=R, reset_em=N) ----------
if "reset" in opt:
    reset = {int(x) for x in opt["reset"].split(",")}
    # ('looks', k, channel): only u[1] names a thing; ('with', a, b) names two
    unit_rows = [
        j
        for j, u in enumerate(units)
        if (u[0] == "with" and (u[1] in reset or u[2] in reset))
        or (u[0] != "with" and u[1] in reset)
    ]
    mask = torch.zeros(g.Wb.shape[0], dtype=torch.bool, device=dev)
    mask[unit_rows] = True
    if PAIRS is not None:
        ur = torch.zeros(U, dtype=torch.bool, device=dev)
        ur[unit_rows] = True
        mask[U : U + PAIRS.shape[1]] = ur[PAIRS[0]] | ur[PAIRS[1]]
    keep_sd = float(g.Wb[:U][~mask[:U]].std())
    say(f"reset things {sorted(reset)}: {int(mask.sum())} of {g.Wb.shape[0]} rows restarted "
        f"(kept rows' spread {keep_sd:.3f})")  # fmt: skip
    base, results = g, []
    for r in range(int(opt.get("resets", 6))):
        gen = torch.Generator(device=dev).manual_seed(5000 + r)
        Wb = base.Wb.clone()
        Wb[mask] = keep_sd * torch.randn(int(mask.sum()), Wb.shape[1], device=dev, generator=gen)
        g_r = Gauss(Wb, base.A, PAIRS)
        for j in range(int(opt.get("reset_em", 8)) + 1):
            g2, ll, acc, raw_places, best = em_step(g_r, kappa)
            if j < int(opt.get("reset_em", 8)):
                g_r = g2
        rp = " ".join(f"{v:.2f}" for v in raw_places.tolist())
        say(f"reset {r}: loglik {ll:.4f}, view accuracy {acc:.3f}, places [{rp}], "
            f"best relabelling {best[0]:.3f}")  # fmt: skip
        results.append((ll, g_r))
    g = max(results, key=lambda x: x[0])[1]
    say(f"kept the reset with loglik {max(r[0] for r in results):.4f}")
if "out" in opt:
    torch.save({"gauss": g}, opt["out"])
