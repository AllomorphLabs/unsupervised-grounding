"""Interventional probe (diagnosis only; uses the hidden labels to pick sentences and to score).

Does inserting a sentence into the trained language model move its summary the way the fact
the sentence reports is encoded? For each agent: real "X becomes hungry" sentences (found with
the hidden labels) are appended to real contexts (cut at a sentence end, the agent normal
there), and the summary after them is compared with the summary after a control sentence (an
event that changes no hunger) on the same contexts. The mean difference is the interventional
effect; it is compared (cosine) with the truth direction (mean summary when the agent is hungry
minus when normal, over real sentences). If the interventional effect points along the truth
direction for both agents, a fact's summary effect can be measured by experiment, with no
posterior and so no self-confirming loop.

    uv run python scripts/diagnostics/interventional_probe.py PAIR [n_ctx=600] [device=cpu]
"""

import sys
from pathlib import Path

import numpy as np
import torch

from grounding.analysis.labels import load_lang_labels
from grounding.data.load import load_lang
from grounding.data.tokens import STOP
from grounding.models.train import load_model

pair = Path(sys.argv[1])
opt = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
n_ctx = int(opt.get("n_ctx", 600))
dev = opt.get("device", "cpu")
rng = np.random.default_rng(0)
data = pair / "data"
lang = load_lang(data)
L = load_lang_labels(data)
lm = load_model(pair / "models" / "lang-ps", dev).eval()
stop = lang.words.index(STOP)
ctx_max = lm.cfg.context if hasattr(lm, "cfg") else 1024
n_ag = 2

S = L.sentences  # episode, step, kind, ?, start
ep_s, step_s, kind_s, start_s = S[:, 0], S[:, 1], S[:, 2], S[:, 4]
idx = np.where(kind_s == 0, 0, step_s + 1)
state = L.states[L.state_start[ep_s] + idx]  # true state each sentence describes
same_ep = np.r_[False, ep_s[1:] == ep_s[:-1]]
prev = np.r_[state[:1], state[:-1]]
hung = state[:, n_ag : 2 * n_ag]
phung = prev[:, n_ag : 2 * n_ag]
held = lang.held_out[ep_s]
ok = same_ep & ~held & (kind_s != 0)


def sentence_tokens(r):
    """Tokens of sentence row r, its stop included."""
    a = start_s[r]
    b = a
    while lang.tokens[b] != stop:
        b += 1
    return lang.tokens[a : b + 1]


# the state before each sentence's step (all sentences of a step share the step's state)
step_prev = L.states[L.state_start[ep_s] + np.maximum(idx - 1, 0)][:, n_ag : 2 * n_ag]
names = [int(x) for x in opt.get("names", "7,11").split(",")]  # from the key: diagnosis only
w_hungry, w_eat = int(opt.get("hungry", 22)), int(opt.get("eat", 14))
cand = np.flatnonzero(ok)[:: int(opt.get("thin", 4))]
has = {}
for r in cand:
    t = set(sentence_tokens(r).tolist())
    has[r] = t
donors, controls = {}, {}
for i in range(n_ag):
    nm, other = names[i], names[1 - i]
    donors[i] = np.array(
        [
            r
            for r, t in has.items()
            if nm in t
            and other not in t
            and w_hungry in t
            and step_prev[r, i] == 0
            and hung[r, i] == 1
        ]
    )
    controls[i] = np.array(
        [
            r
            for r, t in has.items()
            if nm in t
            and other not in t
            and w_hungry not in t
            and w_eat not in t
            and (step_prev[r] == hung[r]).all()
        ]
    )
print({f"agent {i}": (len(donors[i]), len(controls[i])) for i in range(n_ag)}, "(donors, controls)")


@torch.no_grad()
def z_after(ctx_rows, donor_rows):
    """Summary at the end of (episode up to the context sentence's end) + donor sentence."""
    seqs, ends = [], []
    for c, d in zip(ctx_rows, donor_rows, strict=True):
        e = ep_s[c]
        a = lang.episode_start[e]
        cend = start_s[c] + len(sentence_tokens(c))
        s = np.concatenate([lang.tokens[a:cend], sentence_tokens(d)])
        if len(s) > ctx_max:
            s = s[-ctx_max:]
        seqs.append(s)
        ends.append(len(s) - 1)
    out = []
    for k in range(0, len(seqs), 32):
        bs, be = seqs[k : k + 32], ends[k : k + 32]
        T = max(map(len, bs))
        t = torch.full((len(bs), T), stop, dtype=torch.long)
        for r, s in enumerate(bs):
            t[r, : len(s)] = torch.tensor(s.astype(np.int64))
        z = lm.summaries(t.to(dev)).float()
        out.append(z[torch.arange(len(bs)), torch.tensor(be)].cpu())
    return torch.cat(out)


# truth directions from real sentences (summaries at real sentence ends)
eps = rng.choice(np.unique(ep_s[ok]), 300, replace=False)
Zr, Hr = [], []
with torch.no_grad():
    for e in eps:
        rows = np.flatnonzero((ep_s == e) & (kind_s != 0))
        toks = lang.episode(e)
        if len(toks) > ctx_max:
            continue
        ends = [start_s[r] - lang.episode_start[e] + len(sentence_tokens(r)) - 1 for r in rows]
        z = lm.summaries(torch.tensor(toks.astype(np.int64), device=dev)[None])[0].float().cpu()
        Zr.append(z[torch.tensor(ends)])
        Hr.append(torch.tensor(hung[rows]))
Zr, Hr = torch.cat(Zr), torch.cat(Hr)
sd = Zr.std(0) + 1e-6
dirs = {i: ((Zr[Hr[:, i] == 1].mean(0) - Zr[Hr[:, i] == 0].mean(0)) / sd) for i in range(n_ag)}
print(
    f"truth directions: |d0| {float(dirs[0].norm()):.3f}, |d1| {float(dirs[1].norm()):.3f}, "
    f"cos(d0, d1) {float(torch.cosine_similarity(dirs[0], dirs[1], 0)):.3f}"
)

for i in range(n_ag):
    # contexts where agent i is normal (so "becomes hungry" is coherent there)
    cpool = np.flatnonzero(ok & (hung[:, i] == 0))
    ctx = rng.choice(cpool, n_ctx, replace=False)
    zd = z_after(ctx, rng.choice(donors[i], n_ctx))
    zc = z_after(ctx, rng.choice(controls[i], n_ctx))
    eff = ((zd - zc) / sd).mean(0)
    se = ((zd - zc) / sd).std(0).norm() / np.sqrt(n_ctx)
    line = [
        f"intervention 'agent {i} becomes hungry': |effect| {float(eff.norm()):.3f} (noise "
        f"~{float(se):.3f})"
    ]
    for k in range(n_ag):
        cos = float(torch.cosine_similarity(eff, dirs[k], 0))
        proj = float(eff @ dirs[k] / dirs[k].norm() ** 2)
        line.append(
            f"cos with agent {k}'s truth direction {cos:+.3f} (projection {proj:+.2f} of it)"
        )
    print("; ".join(line))


# --- candidate mode (cands="w w w|w w w"): sentences written as words, as the method would build
# them from its tables; each inserted, then the context's real next sentences follow. Reports the
# effect at each later sentence (persistence) against a control insertion, and its cosine with
# the truth directions (diagnosis only).
if "cands" in opt:
    lag_n = int(opt.get("lags", 8))
    ctl_words = opt.get("control", "")
    wid = {x: i for i, x in enumerate(lang.words)}

    def enc(s):
        return np.array([wid[x] for x in s.split()] + [stop], dtype=lang.tokens.dtype)

    agent = int(opt.get("agent", 1))
    cpool = np.flatnonzero(ok & (hung[:, agent] == 0))
    ctx = rng.choice(cpool, n_ctx, replace=False)

    @torch.no_grad()
    def z_lags(sent):
        out = []
        for k in range(0, len(ctx), 16):
            seqs, ends = [], []
            for c in ctx[k : k + 16]:
                e = ep_s[c]
                a = lang.episode_start[e]
                cend = start_s[c] + len(sentence_tokens(c))
                rest = lang.episode(e)[cend - a :]
                stops = np.flatnonzero(rest == stop)[:lag_n]
                cont = rest[: stops[-1] + 1] if len(stops) else rest[:0]
                s = np.concatenate([lang.tokens[a:cend], sent, cont])[:ctx_max]
                e_ = [cend - a + len(sent) - 1] + [cend - a + len(sent) + int(x) for x in stops]
                e_ = [x for x in e_ if x < len(s)]
                e_ = (e_ + [e_[-1]] * (lag_n + 1))[: lag_n + 1]
                seqs.append(s)
                ends.append(e_)
            T = max(map(len, seqs))
            t = torch.full((len(seqs), T), stop, dtype=torch.long)
            for r, s in enumerate(seqs):
                t[r, : len(s)] = torch.tensor(s.astype(np.int64))
            z = lm.summaries(t.to(dev)).float().cpu()
            out.append(torch.stack([z[r, torch.tensor(e)] for r, e in enumerate(ends)]))
        return torch.cat(out)  # n_ctx x (lags+1) x dz

    zc = z_lags(enc(ctl_words))
    SAVED = {}
    for cand in opt["cands"].split("|"):
        zd = z_lags(enc(cand))
        eff = ((zd - zc) / sd).mean(0)  # (lags+1) x dz
        e0 = eff[0]
        prof = [float(eff[k] @ e0 / (e0 @ e0)) for k in range(lag_n + 1)]
        cosd = [float(torch.cosine_similarity(e0, dirs[k], 0)) for k in range(n_ag)]
        cosl = [float(torch.cosine_similarity(eff[k], dirs[agent], 0)) for k in range(lag_n + 1)]
        SAVED[cand] = {"raw": (zd - zc).mean(0)[2:7].mean(0), "sd": sd}
        print(
            f"CAND '{cand}' vs '{ctl_words}': |effect| {float(e0.norm()):.2f}; cos with truth "
            f"dirs {cosd[0]:+.2f}/{cosd[1]:+.2f}; persistence (share of the first effect left) "
            + " ".join(f"{x:+.2f}" for x in prof)
            + "; cos with agent's truth by lag "
            + " ".join(f"{x:+.2f}" for x in cosl)
        )
    if "save" in opt:
        torch.save(SAVED, opt["save"])


# --- cancellation mode (s1="..|..", s2="..|..", neutral="..."): how much of s1's effect is left
# after s2, against after a neutral sentence: the language model's own "which change undoes which"
# structure, to be matched with the world model's. Ratio near 0: s2 undoes s1; near 1: no effect.
if "s1" in opt:
    agent = int(opt.get("agent", 1))
    wid = {x: i for i, x in enumerate(lang.words)}

    def enc2(s):
        return np.array([wid[x] for x in s.split()] + [stop], dtype=lang.tokens.dtype)

    cpool = np.flatnonzero(ok & (hung[:, agent] == 0))
    ctx2 = rng.choice(cpool, n_ctx, replace=False)

    @torch.no_grad()
    def z_end(sents):
        ins = np.concatenate([enc2(s) for s in sents])
        out = []
        for k in range(0, len(ctx2), 32):
            seqs = []
            for c in ctx2[k : k + 32]:
                a = lang.episode_start[ep_s[c]]
                cend = start_s[c] + len(sentence_tokens(c))
                seqs.append(np.concatenate([lang.tokens[a:cend], ins])[-ctx_max:])
            T = max(map(len, seqs))
            t = torch.full((len(seqs), T), stop, dtype=torch.long)
            for r, s in enumerate(seqs):
                t[r, : len(s)] = torch.tensor(s.astype(np.int64))
            z = lm.summaries(t.to(dev)).float().cpu()
            out.append(z[torch.arange(len(seqs)), torch.tensor([len(s) - 1 for s in seqs])])
        return torch.cat(out) / sd

    ctl, neu = opt["control"], opt["neutral"]
    s2s = opt["s2"].split("|")
    print(
        "CANCEL rows s1, columns s2: share of s1's effect left after s2 (vs after the neutral "
        f"'{neu}'); columns: " + " | ".join(s2s)
    )
    base_c = z_end([ctl, neu])
    base_s2 = {s2: z_end([ctl, s2]) for s2 in s2s}
    for s1 in opt["s1"].split("|"):
        e_neu = (z_end([s1, neu]) - base_c).mean(0)
        row = []
        for s2 in s2s:
            e2 = (z_end([s1, s2]) - base_s2[s2]).mean(0)
            row.append(f"{float(e2 @ e_neu / (e_neu @ e_neu)):+.2f}")
        print(
            f"CANCEL '{s1}' (|effect| after neutral {float(e_neu.norm()):.2f}): " + "  ".join(row)
        )
