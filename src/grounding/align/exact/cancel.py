"""The trained language model's cancellation matrix (interventional decipherment, language side). No
labels: the candidate sentences are the corpus's most frequent ones and the contexts are random real
episode beginnings.

For contexts c and sentences s1, s2: e1 = z(c + s1) - z(c) is s1's effect on the summary;
r(s1, s2) = <z(c + s1 + s2) - z(c + s2), e1> / <e1, e1> is the share of it left after s2 (summaries
read at
the last sentence end). Each row is divided by its median, so retention any sentence would cause
cancels
out: R << 1 means s2 undoes s1.

The same computation as ``scripts/diagnostics/cancel_matrix.py``.
"""

from __future__ import annotations

import collections

import numpy as np
import torch

from grounding.data.tokens import EPISODE, STOP


@torch.no_grad()
def cancellation_matrix(
    lang, lm, n: int = 100, n_ctx: int = 32, ctx_sent: int = 12, batch: int = 512, dev="cuda"
) -> dict:
    w = lang.words
    stop, epi = w.index(STOP), w.index(EPISODE)
    use = np.flatnonzero(~lang.held_out)
    cnt = collections.Counter()
    for e in use[:20000]:
        t = lang.episode(e)
        b = 0
        for x in np.flatnonzero(t == stop):
            cnt[tuple(int(v) for v in t[b:x] if v != epi)] += 1
            b = x + 1
    cands = [s for s, _ in cnt.most_common(n)]
    N = len(cands)
    rng = np.random.default_rng(0)
    ctxs = []
    for e in rng.permutation(use):
        t = lang.episode(e)
        ends = np.flatnonzero(t == stop)
        if len(ends) > ctx_sent:
            ctxs.append(t[: ends[ctx_sent - 1] + 1].astype(np.int64))
        if len(ctxs) == n_ctx:
            break
    n_ctx = len(ctxs)
    S = [np.array(list(s) + [stop], dtype=np.int64) for s in cands]

    def z_last(seqs):
        out = []
        for k in range(0, len(seqs), batch):
            chunk = seqs[k : k + batch]
            T = max(map(len, chunk))
            t = torch.full((len(chunk), T), stop, dtype=torch.long)
            for r_, s in enumerate(chunk):
                t[r_, : len(s)] = torch.from_numpy(s)
            z = lm.summaries(t.to(dev)).float()
            out.append(
                z[
                    torch.arange(len(chunk), device=dev),
                    torch.tensor([len(s) - 1 for s in chunk], device=dev),
                ]
            )
        return torch.cat(out)

    z0 = z_last(ctxs)
    z1 = z_last([np.concatenate([c, s]) for s in S for c in ctxs]).view(N, n_ctx, -1)
    sd = z1.reshape(-1, z1.shape[-1]).std(0) + 1e-6
    E1 = (z1 - z0[None]) / sd
    r = torch.zeros(N, N, device=dev)
    for i in range(N):
        z12 = z_last([np.concatenate([c, S[i], s2]) for s2 in S for c in ctxs]).view(N, n_ctx, -1)
        left = (z12 - z1) / sd
        e = E1[i]
        r[i] = (left * e[None]).sum(-1).sum(-1) / (e * e).sum()
    R = r / r.median(1, keepdim=True).values
    words = [" ".join(w[x] for x in s) for s in cands]
    return {
        "cands": cands,
        "words": words,
        "r": r.cpu(),
        "R": R.cpu(),
        "counts": [cnt[s] for s in cands],
        "E1": E1.mean(1).cpu(),
    }


def follows(lang, cands, n_episodes: int = 20000) -> torch.Tensor:
    """How often each candidate sentence comes immediately after each other one in the corpus's own
    episodes (the same training episodes the candidates are drawn from): F[i, j] counts s_j
    directly after s_i. No labels: where F[i, j] is 0 the data never show s_j after s_i, so the
    language model's response to that insertion is unconstrained by its training (log entry 139).
    """
    w = lang.words
    stop, epi = w.index(STOP), w.index(EPISODE)
    index = {tuple(s): k for k, s in enumerate(cands)}
    F = torch.zeros(len(cands), len(cands))
    for e in np.flatnonzero(~lang.held_out)[:n_episodes]:
        t = lang.episode(e)
        b, prev = 0, None
        for x in np.flatnonzero(t == stop):
            k = index.get(tuple(int(v) for v in t[b:x] if v != epi))
            if prev is not None and k is not None:
                F[prev, k] += 1
            prev, b = k, x + 1
    return F
