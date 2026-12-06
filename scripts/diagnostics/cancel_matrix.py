"""The trained language model's cancellation matrix (interventional decipherment, language side).
No labels: the candidate sentences are the corpus's most frequent ones and the contexts are random
real episode beginnings.

For contexts c and sentences s1, s2: e1 = z(c + s1) - z(c) is s1's effect on the summary;
r(s1, s2) = <z(c + s1 + s2) - z(c + s2), e1> / <e1, e1> is the share of it left after s2 (summaries
read at the last sentence end). Each row is then divided by its median, so retention that any
sentence would cause cancels out: R << 1 means s2 undoes s1 (eats after hungry; drops after
takes), R ~ 1 that it leaves s1 alone.

    uv run python scripts/diagnostics/cancel_matrix.py PAIR [n=100] [n_ctx=32] [ctx_sent=12]
        [batch=512] [device=cuda] [out=PATH]
"""

import collections
import sys
import time
from pathlib import Path

import numpy as np
import torch

from grounding.data.load import load_lang
from grounding.data.tokens import EPISODE, STOP
from grounding.models.train import load_model

pair = Path(sys.argv[1])
opt = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
N = int(opt.get("n", 100))
n_ctx = int(opt.get("n_ctx", 32))
ctx_sent = int(opt.get("ctx_sent", 12))  # contexts end after this many sentences (short, fast)
bs = int(opt.get("batch", 512))
dev = opt.get("device", "cuda")
t0 = time.time()
lang = load_lang(pair / "data")
w = lang.words
stop, epi = w.index(STOP), w.index(EPISODE)
lm = load_model(pair / "models" / opt.get("model", "lang-ps"), dev).eval()  # (model=NAME)

# candidate sentences: the most frequent in the (non-held-out) corpus
use = np.flatnonzero(~lang.held_out)
cnt = collections.Counter()
for e in use[:20000]:
    t = lang.episode(e)
    b = 0
    for x in np.flatnonzero(t == stop):
        cnt[tuple(int(v) for v in t[b:x] if v != epi)] += 1
        b = x + 1
cands = [s for s, _ in cnt.most_common(N)]
print(
    f"[{time.time() - t0:.0f}s] {len(cands)} candidates cover "
    f"{sum(cnt[s] for s in cands) / sum(cnt.values()):.3f} of sentences",
    flush=True,
)

# contexts: random episodes cut after ctx_sent sentences
rng = np.random.default_rng(int(opt.get("ctx_seed", 0)))  # (ctx_seed=N) other contexts
ctxs = []
for e in rng.permutation(use):
    t = lang.episode(e)
    ends = np.flatnonzero(t == stop)
    if len(ends) > ctx_sent:
        ctxs.append(t[: ends[ctx_sent - 1] + 1].astype(np.int64))
    if len(ctxs) == n_ctx:
        break
S = [np.array(list(s) + [stop], dtype=np.int64) for s in cands]


@torch.no_grad()
def z_last(seqs):
    """Summary at the last token of each sequence, batched."""
    out = []
    for k in range(0, len(seqs), bs):
        chunk = seqs[k : k + bs]
        T = max(map(len, chunk))
        t = torch.full((len(chunk), T), stop, dtype=torch.long)
        for r, s in enumerate(chunk):
            t[r, : len(s)] = torch.from_numpy(s)
        z = lm.summaries(t.to(dev)).float()
        out.append(
            z[
                torch.arange(len(chunk), device=dev),
                torch.tensor([len(s) - 1 for s in chunk], device=dev),
            ]
        )
    return torch.cat(out)


z0 = z_last(ctxs)  # n_ctx x dz
z1 = z_last([np.concatenate([c, s]) for s in S for c in ctxs]).view(N, n_ctx, -1)
sd = z1.reshape(-1, z1.shape[-1]).std(0) + 1e-6
E1 = (z1 - z0[None]) / sd  # N x n_ctx x dz: each sentence's effect in each context
print(
    f"[{time.time() - t0:.0f}s] single effects done; |effect| median "
    f"{float(E1.mean(1).norm(dim=1).median()):.2f}",
    flush=True,
)
# z(c + s2) is z1[s2]; z(c + s1 + s2) for all pairs, one s1 at a time
r = torch.zeros(N, N, device=dev)
for i in range(N):
    z12 = z_last([np.concatenate([c, S[i], s2]) for s2 in S for c in ctxs]).view(N, n_ctx, -1)
    left = (z12 - z1) / sd  # N(s2) x n_ctx x dz
    e = E1[i]  # n_ctx x dz
    r[i] = (left * e[None]).sum(-1).sum(-1) / (e * e).sum()
    if i % 10 == 0:
        print(f"[{time.time() - t0:.0f}s] row {i}", flush=True)
R = r / r.median(1, keepdim=True).values
words = [" ".join(w[x] for x in s) for s in cands]
if "out" in opt:
    torch.save(
        {
            "cands": cands,
            "words": words,
            "r": r.cpu(),
            "R": R.cpu(),
            "counts": [cnt[s] for s in cands],
            "E1": E1.mean(1).cpu(),
        },
        opt["out"],
    )
# a readable digest: for each of the first rows, the sentences that cancel it most
for i in range(min(N, int(opt.get("show", 20)))):
    o = torch.argsort(R[i])[:3].tolist()
    print(
        f"'{words[i]}' undone most by: "
        + "; ".join(f"'{words[j]}' {float(R[i, j]):.2f}" for j in o)
    )
print(f"[{time.time() - t0:.0f}s] done")
