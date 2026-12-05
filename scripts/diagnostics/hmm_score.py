"""Diagnostic (development pairs only; nothing here reads hidden/): does time pick the right
summary model?

Scores the fit episodes' summary sequences under several saved summary models, two ways:

- time-blind (the split step's objective): each summary on its own, a mixture over the unit views
  the frame stream shows, weighted by how often each appears;
- with time: a hidden Markov model whose hidden chain is the unit view, with transitions counted
  from the frame stream's own episodes (each sentence either stays, with the decipherer's stay
  probability q, or takes one counted step) and its start from the frame stream's episode starts;
  exact forward algorithm, no particles.

Both use only the frame stream's statistics and the language model's summaries: no pairing. The
question is which objective ranks the true-frame summary model (fitted, for diagnosis only, to
the true frames) above the method's own fits. GPU.

    uv run python scripts/diagnostics/hmm_score.py PAIR CONFIG LABEL=STATE[@KEY] ... \
        [views=N] [kappa=X]

STATE is a saved file; KEY picks an entry of a dict of states (main_halves.py saves "fit" and
"oracle"); a fit_trace.py checkpoint holds its state under "state".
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

pair = Path(sys.argv[1])
cfg = DecipherConfig.from_yaml(Path(sys.argv[2]))
specs = [a for a in sys.argv[3:] if "=" in a and a.split("=", 1)[0] not in ("views", "kappa")]
opt = dict(a.split("=", 1) for a in sys.argv[3:] if a.split("=", 1)[0] in ("views", "kappa"))
n_views, kappa = int(opt.get("views", 60000)), float(opt.get("kappa", 1.0))
dev = "cuda"
t0 = time.time()
D = GridDecipherer(pair, cfg, dev)
data = pair / "data"
eps = sample(D.lang, read_record(data).seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, dev)
batches = make_batches(D.lang, eps["fit"], cfg, lm, dev)
standardise(batches)
del lm

# --- the frame stream: unit views, their shares, transitions and starts ------------------------
obs = load_obs(data)
starts = np.append(obs.episode_start, len(obs.frames))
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
order = torch.argsort(cnt, descending=True)[:n_views]
K = len(order)
idx = torch.full((len(uniq),), -1, dtype=torch.long, device=dev)
idx[order] = torch.arange(K, device=dev)
state = torch.full((len(codes),), -1, dtype=torch.long, device=dev)
state[train] = idx[inv]
views = ((uniq[order][:, None] // bits) % 2).float()  # K x U
prior = cnt[order].float()
covered = float(prior.sum() / cnt.sum())
prior = prior / prior.sum()
same_ep = ep[1:] == ep[:-1]
a, b = state[:-1], state[1:]
ok = same_ep & (a >= 0) & (b >= 0)
pairs_ = torch.stack([a[ok], b[ok]])
T = torch.sparse_coo_tensor(pairs_, torch.ones(pairs_.shape[1], device=dev), (K, K)).coalesce()
row = torch.zeros(K, device=dev).index_add_(0, T.indices()[0], T.values())
lonely = row == 0
vals = T.values() / row[T.indices()[0]]
q = float(D.q)
# a sentence stays (q) or takes one counted step (1 - q); views never left stay put
ind = torch.cat([T.indices(), torch.arange(K, device=dev).repeat(2, 1)], 1)
val = torch.cat([(1 - q) * vals, torch.where(lonely, 1.0, q)])
Tq = torch.sparse_coo_tensor(ind, val, (K, K)).coalesce()
TqT = Tq.t().coalesce().to_sparse_csr()
st = state[torch.tensor(obs.episode_start, device=dev)]
st = st[(st >= 0) & train[torch.tensor(obs.episode_start, device=dev)]]
pi0 = torch.zeros(K, device=dev).index_add_(0, st, torch.ones(len(st), device=dev))
pi0 = pi0 / pi0.sum()
print(f"HMM views kept {K} ({covered:.4f} of frames), transitions {T.values().numel()}, "
      f"q {q:.3f}, kappa {kappa} ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip


def load_gauss(spec):
    label, src = spec.split("=", 1)
    path, _, key = src.partition("@")
    s = torch.load(path, map_location=dev, weights_only=False)
    s = s[key] if key else s.get("state", s)
    return label, s["gauss"]


@torch.no_grad()
def scores(g: Gauss):
    MA = Gauss.features(views, D.pairs) @ g.Wb @ g.A  # K x Dz
    mq = 0.5 * (MA * MA).sum(1)
    log_prior, log_pi0 = torch.log(prior), torch.log(pi0.clamp(min=1e-30))
    iid = hmm = 0.0
    n = 0
    for bt in batches:
        Z = bt.z  # Tm x Be x Dz
        real = bt.real
        Tm, Be = real.shape
        alpha = None
        for t in range(Tm):
            r = real[t]
            ZA = Z[t] @ g.A
            e = kappa * (ZA @ MA.T - mq[None] - 0.5 * (ZA * ZA).sum(1, keepdim=True) + g.norm)
            iid += float((torch.logsumexp(e + log_prior[None], 1) * r).sum())
            if alpha is None:
                a_ = e + log_pi0[None]
            else:
                mx = alpha.max(1, keepdim=True).values
                p = torch.exp(alpha - mx)
                prop = (TqT @ p.T).T  # Be x K: sum_k p_k Tq[k, k']
                a_ = torch.log(prop.clamp(min=1e-38)) + mx + e
            lse = torch.logsumexp(a_, 1, keepdim=True)
            a_ = a_ - lse
            hmm += float((lse[:, 0] * r).sum())
            alpha = a_ if alpha is None else torch.where(r[:, None], a_, alpha)
            n += int(r.sum())
    return iid / n, hmm / n


for spec in specs:
    label, g = load_gauss(spec)
    t1 = time.time()
    s_iid, s_hmm = scores(g)
    print(f"HMM {label:24s} time-blind {s_iid:10.4f}   with time {s_hmm:10.4f} "
          f"({time.time() - t1:.0f}s)", flush=True)  # fmt: skip
