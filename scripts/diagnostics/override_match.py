"""Interventional decipherment, the matching step (no labels used in the matching).

Language side (cancel_matrix.py): R_L[s1, s2], the share of sentence s1's effect on the language
model's summary left after s2, against the typical share. World side (joint_exact.py
export_graph=): each change of the frame stream's state graph is typed by the facts (units) it
turns on and off; type t2 overrides t1 by the share of t1's new facts that t2 rewrites. Each
sentence is assigned a world change type so that the two override structures agree (coordinate
descent from random starts; the best agreement is kept). The result is printed with unit names,
to be judged against the key afterwards.

    uv run python scripts/diagnostics/override_match.py CANCEL.pt GRAPH.pt [types=60] [starts=200]
"""

import collections
import sys

import numpy as np
import torch

c = torch.load(sys.argv[1], weights_only=False)
g = torch.load(sys.argv[2], weights_only=False)
opt = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
M = int(opt.get("types", 60))
starts = int(opt.get("starts", 200))
rng = np.random.default_rng(0)

views, src, dst, Tval, units = g["views"], g["src"], g["dst"], g["Tval"], g["units"]
delta = (views[dst] - views[src]).round().long()
moving = delta.abs().sum(1) > 0
sig = collections.Counter()
weight = collections.defaultdict(float)
for d, p in zip(delta[moving].tolist(), Tval[moving].tolist(), strict=True):
    key = (tuple(i for i, x in enumerate(d) if x > 0), tuple(i for i, x in enumerate(d) if x < 0))
    sig[key] += 1
    weight[key] += p
types = [((), ())] + [
    k for k, _ in sorted(weight.items(), key=lambda kv: -kv[1])[: M - 1]
]  # 0: no change
M = len(types)


def name(u):
    x = units[u]
    return "/".join(str(v) for v in x)


def override(t1, t2):
    """Share of t1's new facts (or, with none, the facts it ended) that t2 rewrites."""
    on1, off1 = set(t1[0]), set(t1[1])
    base = on1 or off1
    if not base:
        return 0.0
    touched = set(t2[0]) | set(t2[1])
    return len(base & touched) / len(base)


W = np.array([[override(a, b) for b in types] for a in types])  # override strength, 0..1
if opt.get("facts") == "1":
    # per-fact transitions (unit on / unit off) and "no change"; f1 is overridden by f2 by the
    # probability, under the frame world model's change probabilities, that f1's unit flips back
    # in a change where f2 happens (eating -> hunger ends, a new place -> the old one ends)
    U = views.shape[1]
    p = Tval[moving].double()
    on = (delta[moving] > 0).double() * p[:, None]  # changes x U (weighted)
    off = (delta[moving] < 0).double() * p[:, None]
    ind = torch.cat([(delta[moving] > 0).double(), (delta[moving] < 0).double()], 1)  # f2 happens
    wsum = torch.cat([on, off], 1).sum(0).clamp(min=1e-12)  # weight of each f2
    back = torch.cat([off, on], 1)  # f1 = (u on) is undone by u off; f1 = (u off) by u on
    Wf = (ind.T @ back).numpy() / wsum.numpy()[:, None]  # [f2, f1]: P(f1 flips back | f2)
    Wf = Wf.T  # [f1, f2]
    types = [((), ())] + [((u,), ()) for u in range(U)] + [((), (u,)) for u in range(U)]
    keep = [0] + [1 + j for j in range(2 * U) if float(wsum[j]) > 1e-9]
    types = [types[k] for k in keep]
    W = np.zeros((len(keep), len(keep)))
    W[1:, 1:] = Wf[np.ix_([k - 1 for k in keep[1:]], [k - 1 for k in keep[1:]])]
    M = len(types)
    print(f"per-fact transitions: {M - 1} (+ no change)")
R = c["R"].numpy()
N = R.shape[0]
L = np.clip(1.0 - R, 0.0, 1.0)  # the language model's override strength
np.fill_diagonal(L, np.nan)  # a sentence trivially overrides itself
cnt = np.array(c["counts"], dtype=float)
wt = np.sqrt(cnt / cnt.sum())
mask = ~np.isnan(L)
L0 = np.nan_to_num(L)
WW = wt[:, None] * wt[None, :] * mask


def cost(pi):
    return float((WW * (L0 - W[np.ix_(pi, pi)]) ** 2).sum())


cap = int(opt.get("cap", 0))
best, best_pi = np.inf, None
for _s in range(starts):
    pi = rng.integers(0, M, N)
    if cap:  # a feasible start: each type at most cap times
        pi = rng.permutation(np.repeat(np.arange(M), cap))[:N] if M * cap >= N else pi
    for _sweep in range(20):
        changed = 0
        for i in rng.permutation(N):
            # cost terms involving i as row and as column, for every candidate type
            rows = (WW[i] * (L0[i][None, :] - W[:, pi]) ** 2).sum(1)
            cols = (WW[:, i] * (L0[:, i][None, :] - W[pi][:, :].T) ** 2).sum(1)
            tot = rows + cols
            if cap:
                used = np.bincount(np.delete(pi, i), minlength=M)
                tot = np.where((used >= cap) & (np.arange(M) != 0), np.inf, tot)
            new = int(np.argmin(tot))
            if new != pi[i]:
                pi[i], changed = new, changed + 1
        if not changed:
            break
    cst = cost(pi)
    if cst < best:
        best, best_pi = cst, pi.copy()
print(f"{N} sentences, {M} world change types; best agreement cost {best:.4f} over {starts} starts")
for i in np.argsort(-cnt)[: int(opt.get("show", 40))]:
    t = types[best_pi[i]]
    desc = (
        "no change"
        if not t[0] and not t[1]
        else ("+" + ",".join(name(u) for u in t[0]) + " -" + ",".join(name(u) for u in t[1]))
    )
    print(f"{c['words'][i]:32s} -> {desc}")
if "out" in opt:
    torch.save({"pi": best_pi, "types": types, "cost": best}, opt["out"])
