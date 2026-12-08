"""The world-state graph the exact engine decodes on, built from the observation stream alone.

States are the unit views the frame stream shows (each a set of facts that are on). Possible changes
come from the world model, not the sample: every type of change seen anywhere (which facts switch on
and off) is a candidate in every state where it applies, scored by the trained frame model and
normalised per state; changes below ``tau`` of their state's most likely change are pruned. Staying
is always possible. No truth and no symmetry group are used.

The operations follow the prototype (``scripts/diagnostics/joint_exact.py`` with ``graph=model
graph_support=types``) one for one, so the two give the same graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import COUNTS


@dataclass
class WorldGraph:
    views: torch.Tensor  # K x U: which facts each state has on
    rep_frames: np.ndarray  # K frames: one drawing per state, to decode states for scoring
    src: torch.Tensor  # changes: from state
    dst: torch.Tensor  # changes: to state (staying is a change to the same state)
    Tval: torch.Tensor  # changes: P(change | state), normalised per state
    pi0: torch.Tensor  # K: where episodes start
    q: float  # the stay probability between sentences
    bits: torch.Tensor  # U: powers of two, to code a view as one integer

    @property
    def K(self) -> int:
        return self.views.shape[0]


def _codes(views: torch.Tensor, bits: torch.Tensor):
    V = views.round().long()
    code = (V * bits).sum(1)
    order = torch.argsort(code)
    return V, code, order, code[order]


def _lookup(sorted_codes, order, c):
    pos = torch.searchsorted(sorted_codes, c).clamp(max=len(sorted_codes) - 1)
    hit = sorted_codes[pos] == c
    return torch.where(hit, order[pos], torch.full_like(pos, -1))


@torch.no_grad()
def model_probs(fm, rep_frames: np.ndarray, src, dst, K: int, dev) -> torch.Tensor:
    """The frame model's probability of each change's destination frame given its source frame,
    normalised over each state's changes."""
    rep_f = torch.tensor(rep_frames, dtype=torch.float32, device=dev)
    H = torch.cat([fm.context(rep_f[i : i + 4096, None])[:, 0] for i in range(0, K, 4096)])
    lp = torch.cat(
        [
            fm.log_prob_next(H[src[i : i + 16384]], rep_f[dst[i : i + 16384]])
            for i in range(0, len(src), 16384)
        ]
    )
    del H, rep_f
    mx = torch.full((K,), -float("inf"), device=dev).scatter_reduce(0, src, lp, "amax")
    w = torch.exp(lp - mx[src])
    return w / torch.zeros(K, device=dev).index_add_(0, src, w)[src]


def build_graph(
    D, obs, tau: float = 1e-3, support_cache: Path | None = None, log=print
) -> WorldGraph:
    """The world-model graph for decipherer ``D`` (its unit view and frame model) and observation
    stream ``obs``; the pruned support is cached at ``support_cache`` when given."""
    dev = D.dev
    U = D.U
    bits = 2 ** torch.arange(U, device=dev, dtype=torch.int64)
    codes = []
    for i in range(0, len(obs.frames), 65536):
        v = D.view(torch.tensor(obs.frames[i : i + 65536], dtype=torch.float32, device=dev))
        codes.append((v.round().long() * bits).sum(1))
    codes = torch.cat(codes)
    ep = torch.tensor(
        np.searchsorted(obs.episode_start, np.arange(len(obs.frames)), side="right") - 1, device=dev
    )
    train = ~torch.tensor(obs.held_out, device=dev)[ep]
    tr_idx = torch.nonzero(train).flatten()
    uniq, inv = torch.unique(codes[train], return_inverse=True)
    K = len(uniq)
    views = ((uniq[:, None] // bits) % 2).float()
    first = torch.full((K,), len(codes), dtype=torch.long, device=dev)
    first.scatter_reduce_(0, inv, tr_idx, "amin")
    rep_frames = obs.frames[first.cpu().numpy()]
    state = torch.full((len(codes),), -1, dtype=torch.long, device=dev)
    state[train] = inv
    same = ep[1:] == ep[:-1]
    a, b = state[:-1], state[1:]
    ok = same & (a >= 0) & (b >= 0)
    E2 = torch.stack([a[ok], b[ok]])
    Tc = torch.sparse_coo_tensor(E2, torch.ones(E2.shape[1], device=dev), (K, K)).coalesce()
    src, dst = Tc.indices()
    est = torch.tensor(obs.episode_start, device=dev)
    st = state[est][(state[est] >= 0) & train[est]]
    pi0 = torch.zeros(K, device=dev).index_add_(0, st, torch.ones(len(st), device=dev))
    pi0 = pi0 / pi0.sum()

    if getattr(D.cfg, "frame_model", None) == COUNTS:
        # (the lookup-table control) the changes seen between consecutive frames, with their
        # counted frequencies, in place of the world model's; a state never seen to change stays
        cnt = Tc.values()
        loop = src == dst
        has_loop = torch.zeros(K, dtype=torch.bool, device=dev)
        has_loop[src[loop]] = True
        add = torch.nonzero(~has_loop).flatten()
        src = torch.cat([src, add])
        dst = torch.cat([dst, add])
        cnt = torch.cat([cnt, torch.zeros(len(add), device=dev)])
        tot = torch.zeros(K, device=dev).index_add_(0, src, cnt)
        cnt = torch.where((tot[src] == 0) & (src == dst), torch.ones_like(cnt), cnt)
        tot = torch.zeros(K, device=dev).index_add_(0, src, cnt)
        Tval = cnt / tot[src]
        order = torch.argsort(src * K + dst)
        src, dst, Tval = src[order], dst[order], Tval[order]
        log(f"counted transitions (lookup table): {len(src)} changes")
        return WorldGraph(views, rep_frames, src, dst, Tval, pi0, float(D.q), bits)
    if support_cache is not None and Path(support_cache).exists():
        g = torch.load(support_cache, map_location=dev, weights_only=False)
        src, dst, Tval = g["src"].to(dev), g["dst"].to(dev), g["Tval"].to(dev)
        log(f"world-model support from the cache {support_cache}: {len(src)} changes")
    else:
        V_, code_, order_, sc_ = _codes(views, bits)
        sig = torch.unique(V_[dst] - V_[src], dim=0)
        new = [torch.stack([torch.arange(K, device=dev), torch.arange(K, device=dev)])]  # staying
        for d_ in sig:
            on_, off_ = d_ > 0, d_ < 0
            if not (on_.any() or off_.any()):
                continue
            ok_ = (V_[:, off_] == 1).all(1) & (V_[:, on_] == 0).all(1)
            s_i = torch.nonzero(ok_).flatten()
            t_i = _lookup(sc_, order_, code_[s_i] + (d_ * bits).sum())
            keep_ = t_i >= 0
            new.append(torch.stack([s_i[keep_], t_i[keep_]]))
        E_ = torch.cat(new, 1)
        key = torch.unique(E_[0] * K + E_[1])
        src_c, dst_c = key // K, key % K
        p_c = model_probs(D.fm, rep_frames, src_c, dst_c, K, dev)
        best = torch.zeros(K, device=dev).scatter_reduce(0, src_c, p_c, "amax")
        keep = p_c >= tau * best[src_c]
        src, dst = src_c[keep], dst_c[keep]
        Tval = p_c[keep] / torch.zeros(K, device=dev).index_add_(0, src, p_c[keep])[src]
        log(
            f"world-model support: {len(src_c)} candidate changes from {len(sig)} change types; "
            f"kept {len(src)} "
            f"(tau {tau:g})"
        )
        if support_cache is not None:
            torch.save({"src": src.cpu(), "dst": dst.cpu(), "Tval": Tval.cpu()}, support_cache)
    return WorldGraph(views, rep_frames, src, dst, Tval, pi0, float(D.q), bits)
