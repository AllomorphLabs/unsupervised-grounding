"""Probe (split trials faster, decision 49): accelerated EM (SQUAREM) and coarse-to-fine trials.

A split step's time is almost all trials (split_trace.py): each restarts some facts' effects
and refits the summary model by EM, up to 60 iterations, each a pass over every summary and view.
From a saved before-split state this runs the split step as frozen, recording every distinct
trial (its starting fit, its move and whether it was accepted), then replays each trial:

1. ``squarem``: the same EM map, accelerated by SQUAREM (Varadhan and Roland, 2008: two EM steps,
   an extrapolated step along them, then one EM step from there; a step that lowers the
   likelihood falls back to plain EM). Counts passes over the data, the final likelihood, and
   whether the trial would be accepted.
2. ``coarse``: plain EM with only the commonest ``coarse`` views (renormalised), accepting if the
   trial beats its starting fit on those views; against the full trial's decision. A coarse
   stage may let a trial through that the full one rejects (it would then run in full), but must
   never reject one the full trial accepts.

The replicated plain EM is checked against the recorded trial results (same likelihoods). GPU.

    uv run python scripts/diagnostics/trial_speed_probe.py PAIR CHECKPOINT [coarse views]
        [nosquarem]

The coarse stage's baseline is the trial's starting fit refitted on the coarse views with no move
(the same EM, from the same start): a start fitted on all the views is beaten on the coarse ones
by almost any refit, so it can't be the baseline.
"""

import itertools
import sys
import time
from pathlib import Path

import torch

from grounding.align import latent
from grounding.align.decipher import (
    DecipherConfig,
    Gauss,
    GridDecipherer,
    make_batches,
    sample,
    standardise,
)
from grounding.models.train import load_model
from grounding.runs.record import read_record

pair, ck = Path(sys.argv[1]), Path(sys.argv[2])
coarse_n = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 5000
use_squarem = "nosquarem" not in sys.argv[3:]
tols = [float(a[4:]) for a in sys.argv[3:] if a.startswith("tol=")]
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

# -- record the frozen split step's distinct trials ------------------------------------------
trials, seen = [], set()
try0 = latent._try


def recording(z_, views_, prior_, best, moves, iterations, judge=None, cache=None):
    out = try0(z_, views_, prior_, best, moves, iterations, judge, cache)
    key = (id(best), tuple((int(j), w.cpu().numpy().tobytes()) for j, w in moves.items()))
    if key not in seen:
        seen.add(key)
        trials.append((best, {j: w.clone() for j, w in moves.items()}, out))
    return out


latent._try = recording
t = time.perf_counter()
latent.split_moves(
    z,
    views,
    prior,
    start,
    weakest=cfg.split_weakest,
    rounds=cfg.split_rounds,
    together=together if cfg.split_together else None,
    orders=cfg.split_orders,
    log=lambda s: None,
)
latent._try = try0
n_acc = sum(o is not None for _, _, o in trials)
print(
    f"{ck.parent.name}: frozen split step {time.perf_counter() - t:.0f}s, {len(trials)} "
    f"distinct trials, {n_acc} accepted",
    flush=True,
)

# -- the EM map, as fit_latent does it ------------------------------------------------------
P_full = Gauss.features(views, None)
zz = z.T @ z
Dd = z.shape[1]
eye_d = torch.eye(Dd, device=z.device)


def em_map(Wb, A, vv, pp, P):
    """One EM step: the log-likelihood at (Wb, A), and the next (Wb, Sigma, A)."""
    logp = torch.log(pp.clamp(min=1e-12))
    ll, R, RZ = latent._loglik(z, vv, logp, Gauss(Wb, A, None), 2048, 1.0)
    XtX = P.T @ (P * R[:, None])
    Wb2 = torch.linalg.solve(XtX + 1e-2 * torch.eye(P.shape[1], device=z.device), P.T @ RZ)
    M = P @ Wb2
    cross = RZ.T @ M
    Sig = (zz - cross - cross.T + M.T @ (M * R[:, None])) / len(z)
    Sig = (Sig + Sig.T) / 2 + 1e-3 * eye_d
    return ll, Wb2, Sig, torch.linalg.inv(torch.linalg.cholesky(Sig)).T


def init_of(best, moves, pp, vv):
    Wb = best.gauss.Wb.clone()
    for j, w in moves.items():
        Wb[j] = w
        Wb[-1] = Wb[-1] - (pp @ vv[:, j]) * w
    return Wb, best.gauss.A.clone()


def plain(best, moves, vv, pp, P, iters=60, tol=1e-5):
    Wb, A = init_of(best, moves, pp, vv)
    ll, passes = -float("inf"), 0
    for _ in range(iters):
        ll_new, Wb, _, A = em_map(Wb, A, vv, pp, P)
        passes += 1
        if abs(ll_new - ll) < tol:
            ll = ll_new
            break
        ll = ll_new
    return ll, Wb, A, passes


def squarem(best, moves, vv, pp, P, budget=60):
    Wb, A = init_of(best, moves, pp, vv)
    Sig = torch.linalg.inv(A.T @ A)  # A = inv(chol(Sigma)).T, so Sigma = inv(A^T A)
    ll_prev, passes = -float("inf"), 0
    while passes < budget:
        ll0, Wb1, Sig1, A1 = em_map(Wb, A, vv, pp, P)
        ll1, Wb2, Sig2, A2 = em_map(Wb1, A1, vv, pp, P)
        passes += 2
        if abs(ll1 - ll0) < 1e-5 or abs(ll0 - ll_prev) < 1e-5:
            return ll1, Wb2, A2, passes
        r = torch.cat([(Wb1 - Wb).flatten(), (Sig1 - Sig).flatten()])
        v = torch.cat([(Wb2 - 2 * Wb1 + Wb).flatten(), (Sig2 - 2 * Sig1 + Sig).flatten()])
        alpha = min(-1.0, -float(r.norm() / v.norm().clamp(min=1e-30)))
        Wbp = Wb - 2 * alpha * (Wb1 - Wb) + alpha**2 * (Wb2 - 2 * Wb1 + Wb)
        Sigp = Sig - 2 * alpha * (Sig1 - Sig) + alpha**2 * (Sig2 - 2 * Sig1 + Sig)
        Sigp = (Sigp + Sigp.T) / 2
        L, info = torch.linalg.cholesky_ex(Sigp)
        if int(info) != 0:
            Wb, Sig, A, ll_prev = Wb2, Sig2, A2, ll1
            continue
        Ap = torch.linalg.inv(L).T
        llp, Wb3, Sig3, A3 = em_map(Wbp, Ap, vv, pp, P)
        passes += 1
        if llp < ll1 - 1e-6:  # the extrapolation went downhill: keep the plain steps
            Wb, Sig, A, ll_prev = Wb2, Sig2, A2, ll1
        else:
            if abs(llp - ll1) < 1e-5:
                return llp, Wb3, A3, passes
            Wb, Sig, A, ll_prev = Wb3, Sig3, A3, llp
    return ll_prev, Wb, A, passes


def full_ll(Wb, A):
    logp = torch.log(prior.clamp(min=1e-12))
    return latent._loglik(z, views, logp, Gauss(Wb, A, None), 2048, 1.0)[0]


# -- replay ---------------------------------------------------------------------------------
vc, pc = views[:coarse_n], prior[:coarse_n] / prior[:coarse_n].sum()
P_c = Gauss.features(vc, None)
rows = []
base_cache: dict = {}
for best, moves, out in trials:
    ok_ref = out is not None
    llp, Wbp, Ap, np_ = plain(best, moves, views, prior, P_full)
    acc_p = llp > best.loglik + 1e-4
    if use_squarem:
        lls, Wbs, As, ns = squarem(best, moves, views, prior, P_full)
        acc_s = full_ll(Wbs, As) > best.loglik + 1e-4
    else:
        lls, ns, acc_s = llp, np_, acc_p
    if id(best) not in base_cache:  # the start refitted on the coarse views, with no move
        base_cache[id(best)] = plain(best, {}, vc, pc, P_c)
    base_c = base_cache[id(best)][0]
    llc, _, _, nc = plain(best, moves, vc, pc, P_c)
    acc_c = llc > base_c + 1e-4
    rows.append((ok_ref, acc_p, llp, np_, acc_s, lls, ns, acc_c, nc))
n = len(rows)
rep = sum(r[0] == r[1] for r in rows)
print(f"  replicated plain EM agrees with the recorded decisions: {rep}/{n}")
tp, ts = sum(r[3] for r in rows), sum(r[6] for r in rows)
print(f"  plain: {tp} passes in all; squarem: {ts} passes ({tp / max(1, ts):.1f}x fewer)")
same = sum(r[1] == r[4] for r in rows)
d = [r[5] - r[2] for r in rows]
print(
    f"  squarem decisions same as plain: {same}/{n}; final likelihood minus plain's: "
    f"min {min(d):+.5f}, max {max(d):+.5f}"
)
miss = sum(r[1] and not r[7] for r in rows)
extra = sum(r[7] and not r[1] for r in rows)
passed = sum(r[7] for r in rows)
nb_all = sum(v[3] for v in base_cache.values())  # the baselines' refits count too
cost = (sum(r[8] for r in rows) + nb_all) * coarse_n / len(views) + sum(r[3] for r in rows if r[7])
print(
    f"  coarse ({coarse_n} views): rejects a trial the full one accepts: {miss}; lets through "
    f"one it rejects: {extra}; passed to the full stage {passed}/{n}; work against plain "
    f"{cost / sum(r[3] for r in rows):.2f}",
    flush=True,
)
# -- looser convergence: the same plain EM stopped at a coarser tolerance ---------------------
for tol in tols:
    passes = changed = 0
    for (best, moves, _), r in zip(trials, rows, strict=True):
        ll, _, _, nt = plain(best, moves, views, prior, P_full, tol=tol)
        passes += nt
        changed += (ll > best.loglik + 1e-4) != r[1]
    print(
        f"  tolerance {tol:g}: {passes} passes ({tp / passes:.2f}x fewer than 1e-5); "
        f"decisions changed {changed}/{n}",
        flush=True,
    )
