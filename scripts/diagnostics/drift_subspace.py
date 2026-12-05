"""The language model's drift directions, by intervention (no labels; the key only for a diagnostic
printout). A next-sentence predictor's summary anticipates: after an event, some directions keep
moving while nothing is said (hunger returning after eating). For each frequent sentence s, inserted
into random real contexts and followed by the context's real next sentences, the effect against no
insertion is tracked over the following sentences; its drift is the change from the first sentence
after to the last. The drift vectors of all candidates, stacked, give the drift subspace (SVD).

    uv run python scripts/diagnostics/drift_subspace.py PAIR [n=40] [n_ctx=48] [lags=8] [rank=3]
        [device=cpu] [out=PATH]
"""

import collections
import sys
from pathlib import Path

import numpy as np
import torch

from grounding.data.load import load_lang
from grounding.data.tokens import EPISODE, STOP
from grounding.models.train import load_model

pair = Path(sys.argv[1])
opt = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
N, n_ctx, lags, rank = (
    int(opt.get(k, d)) for k, d in (("n", 40), ("n_ctx", 48), ("lags", 8), ("rank", 3))
)
dev = opt.get("device", "cpu")
lang = load_lang(pair / "data")
w = lang.words
stop, epi = w.index(STOP), w.index(EPISODE)
lm = load_model(pair / "models" / "lang-ps", dev).eval()
use = np.flatnonzero(~lang.held_out)
cnt = collections.Counter()
for e in use[:20000]:
    t = lang.episode(e)
    b = 0
    for x in np.flatnonzero(t == stop):
        cnt[tuple(int(v) for v in t[b:x] if v != epi)] += 1
        b = x + 1
cands = [np.array(list(s) + [stop], dtype=np.int64) for s, _ in cnt.most_common(N)]
rng = np.random.default_rng(1)
ctx = []  # (prefix up to a sentence end, the next `lags` sentences)
for e in rng.permutation(use):
    t = lang.episode(e).astype(np.int64)
    ends = np.flatnonzero(t == stop)
    if len(ends) < 12 + lags:
        continue
    k = int(rng.integers(6, len(ends) - lags))
    pre = t[: ends[k - 1] + 1]
    if opt.get("cont", "neutral") == "real":  # (contaminated by revision: the real continuation can
        cont = t[ends[k - 1] + 1 : ends[k - 1 + lags] + 1]  # contradict the inserted sentence)
    else:  # neutral: the corpus's most frequent sentence repeated; contradicts nothing inserted, so
        cont = np.tile(cands[0], lags)  # any drift is the model's own anticipation as time passes
    ctx.append((pre, cont))
    if len(ctx) == n_ctx:
        break


@torch.no_grad()
def traj(insert):
    """Summaries at each continuation sentence end (n_ctx x lags x dz), with `insert` before it."""
    seqs, ends_ = [], []
    for pre, cont in ctx:
        s = np.concatenate([pre, insert, cont])
        c_end = len(pre) + len(insert) + np.flatnonzero(cont == stop)
        seqs.append(s)
        ends_.append(c_end[:lags])
    T = max(map(len, seqs))
    t = torch.full((len(seqs), T), stop, dtype=torch.long)
    for r, s in enumerate(seqs):
        t[r, : len(s)] = torch.from_numpy(s)
    z = lm.summaries(t.to(dev)).float().cpu()
    return torch.stack([z[r, torch.from_numpy(e)] for r, e in enumerate(ends_)])


base = traj(np.zeros(0, dtype=np.int64))
sd = base.reshape(-1, base.shape[-1]).std(0) + 1e-6
drifts, names = [], []
for s in cands:
    eff = ((traj(s) - base) / sd).mean(0)  # lags x dz
    drifts.append(eff[-1] - eff[0])
    names.append(" ".join(w[x] for x in s[:-1]))
Dm = torch.stack(drifts)  # N x dz (standardised units)
U_, S_, Vh = torch.linalg.svd(Dm, full_matrices=False)
print("drift singular values:", " ".join(f"{float(x):.2f}" for x in S_[:8]))
share = (S_[:rank] ** 2).sum() / (S_**2).sum()
print(f"top {rank} directions carry {float(share):.2f} of the drift")
top = torch.argsort(-Dm.norm(dim=1))[:8]
print("largest drifts:", "; ".join(f"'{names[i]}' {float(Dm[i].norm()):.2f}" for i in top.tolist()))
if "out" in opt:
    torch.save({"V": Vh[:rank], "S": S_, "sd": sd, "drifts": Dm, "names": names}, opt["out"])
