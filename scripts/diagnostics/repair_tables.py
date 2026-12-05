"""Interventional repair of the word tables (no labels used in the repair; the key only prints).

For each fact transition f (a unit turning on or off): the passive choice is the candidate sentence
the fit's word tables favour (log-likelihood under f's tables against the background's, so length
does not decide). Each candidate s is also scored by consistency: its measured override relations
in the language model (cancel_matrix.py) against the world model's for f (override_match.py's
per-fact structure), relative to the sentences currently mapped to the other facts. The two are
combined softly, P(s | f) proportional to exp(lift / T_lift + consistency / T_cons), never by a hard
threshold. Tie rule: if the passive choice's combined score is within ``tie`` of the best, the
passive choice is kept, so exactly symmetric alternatives (A's sentence or B's) are never decided by
the repair. A few sweeps, each fact updated given the others.

    uv run python scripts/diagnostics/repair_tables.py CANCEL.pt GRAPH.pt TABLES.pt@KEY
        [t_lift=1] [t_cons=0.05] [tie=0.5] [sweeps=3] [out=PATH]
"""

import sys

import numpy as np
import torch

c = torch.load(sys.argv[1], weights_only=False)
g = torch.load(sys.argv[2], weights_only=False)
tp, _, tk = sys.argv[3].partition("@")
t = torch.load(tp, map_location="cpu", weights_only=False)[tk]["t"]
opt = dict(a.split("=", 1) for a in sys.argv[4:] if "=" in a)
T_lift, T_cons = float(opt.get("t_lift", 1.0)), float(opt.get("t_cons", 0.05))
tie, sweeps = float(opt.get("tie", 0.5)), int(opt.get("sweeps", 3))

units, views, src, dst, Tval = g["units"], g["views"], g["src"], g["dst"], g["Tval"]
U = views.shape[1]
words, cands = c["words"], c["cands"]
N = len(cands)

# --- world side: per-fact override structure (as override_match.py facts=1) ---------------------
delta = (views[dst] - views[src]).round().long()
moving = delta.abs().sum(1) > 0
p = Tval[moving].double()
on = (delta[moving] > 0).double() * p[:, None]
off = (delta[moving] < 0).double() * p[:, None]
ind = torch.cat([(delta[moving] > 0).double(), (delta[moving] < 0).double()], 1)
wsum = torch.cat([on, off], 1).sum(0)
back = torch.cat([off, on], 1)
Wf = ((ind.T @ back).numpy() / wsum.clamp(min=1e-12).numpy()[:, None]).T  # [f1, f2], f in 0..2U-1
facts = [f for f in range(2 * U) if float(wsum[f]) > 1e-9]


def fname(f):
    u = f % U
    return ("+" if f < U else "-") + "/".join(str(v) for v in units[u])


# --- language side ----------------------------------------------------------------------------
L = np.clip(1.0 - c["R"].numpy(), 0.0, 1.0)
if opt.get("self", "measured") != "measured":
    np.fill_diagonal(L, np.nan)  # (old) a sentence's self-override left out

# --- the tables' lift of each candidate sentence under each fact transition ---------------------
# moved-sentence word probability per position: l0 * p0 + lc * pc[f] (state and actor parts left
# out: they don't depend on which fact changed); lift = log P(s | f) - log P(s | background)
lam = t.lam  # J x (background, focus fact, actor word): the method's 3-way mixture
J = t.pc.shape[0]
lift = np.zeros((N, 2 * U))
for i, s in enumerate(cands):
    for j, w in enumerate(list(s)[:J]):
        l0, lc = float(lam[j, 0]), float(lam[j, 1])
        bg = float(t.p0[j][w])
        pf = t.pc[j][:, w].numpy()[: 2 * U]  # features U..3U-1 -> fact transitions 0..2U-1
        lift[i] += np.log(l0 * bg + lc * pf + 1e-12)
# specificity: log P(f | s) with a flat prior over the fact transitions that occur (the sentence's
# length and common words cancel, as every fact sees the same words)
occ = np.full(2 * U, -np.inf)
occ[[f for f in range(2 * U) if float(wsum[f]) > 1e-9]] = 0.0
lift = lift + occ[None]
lift = lift - np.logaddexp.reduce(lift, axis=1, keepdims=True)
lift = np.where(np.isfinite(lift), lift, -1e9)
passive = {f: int(np.argmax(lift[:, f])) for f in facts}
cur = dict(passive)


def consistency(f, s):
    """Scale-free agreement of s's override profile with f's world profile (row and column
    correlations over the other facts' current sentences): a generic "the agent was mentioned
    again" offset or a different scale in the language model doesn't count."""
    if opt.get("cons", "corr") == "sq":
        tot, n = 0.0, 0
        for g_, s2 in cur.items():
            if g_ == f:
                continue
            a, b = L[s, s2], L[s2, s]
            if not np.isnan(a):
                tot += (a - Wf[f, g_]) ** 2
                n += 1
            if not np.isnan(b):
                tot += (b - Wf[g_, f]) ** 2
                n += 1
        return -tot / max(n, 1)
    gs = [g_ for g_ in cur if g_ != f]
    s2 = np.array([cur[g_] for g_ in gs])
    out = 0.0
    for x, y in ((L[s, s2], Wf[f, gs]), (L[s2, s], Wf[gs, f])):
        m = ~np.isnan(x)
        x, y = x[m], y[m]
        if x.std() < 1e-9 or y.std() < 1e-9:
            continue
        out += float(np.corrcoef(x, y)[0, 1])
    return out / 2


for sw in range(sweeps):
    changed = 0
    for f in facts:
        cons = np.array([consistency(f, s) for s in range(N)])
        score = lift[:, f] / T_lift + cons / T_cons
        best = int(np.argmax(score))
        new = passive[f] if score[passive[f]] >= score[best] - tie else best
        if new != cur[f]:
            cur[f], changed = new, changed + 1
    print(f"sweep {sw + 1}: {changed} facts changed sentence")

show = [int(x) for x in opt.get("show", "").split(",") if x] or facts
for f in show:
    cons = np.array([consistency(f, s) for s in range(N)])
    score = lift[:, f] / T_lift + cons / T_cons
    pr = np.exp(score - score.max())
    pr /= pr.sum()
    mark = "" if cur[f] == passive[f] else "   <- repaired"
    print(
        f"{fname(f):22s} passive '{words[passive[f]]}'  ->  '{words[cur[f]]}' (P "
        f"{pr[cur[f]]:.2f}){mark}"
    )
if "out" in opt:
    torch.save({"passive": passive, "repaired": cur, "facts": facts, "lift": lift}, opt["out"])
for f in [int(x) for x in opt.get("rank", "").split(",") if x]:
    cons = np.array([consistency(f, s) for s in range(N)])
    o = np.argsort(-cons)[:6]
    print(
        f"{fname(f)} consistency ranking: "
        + "; ".join(f"'{words[s]}' {cons[s]:+.4f} (lift {lift[s, f]:+.1f})" for s in o)
        + f"; passive '{words[passive[f]]}' {cons[passive[f]]:+.4f}"
    )
