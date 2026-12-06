"""Bounded profile of the exact engine's passes at main size (scratch): a few chunks of one batch
only (the last profile ran the computer out of memory). Per pass kind: wall ms per sentence step
(synchronised), then the GPU's top kernels and the CPU's top operations over two chunks.

    python profile_main.py PAIR CONFIG SUPPORT CANCEL
"""

import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from grounding.align.decipher import DecipherConfig, GridDecipherer
from grounding.align.exact.estep import _empty
from grounding.align.exact.search import new_fit, prepare
from grounding.align.exact.summary import SummaryFitter

pair, config, support, cancel = sys.argv[1:5]
D = GridDecipherer(Path(pair), DecipherConfig.from_yaml(Path(config)), "cuda")
P = prepare(
    D,
    support_cache=Path(support) if support != "-" else None,
    cancel=torch.load(cancel, weights_only=False) if cancel != "-" else None,
    log=lambda s: None,
)
m = sorted(D.matchings(), key=D.count_mismatch)[0]
f, dec = new_fit(P, m, sampler="v2", fused=True, cache=False, estep="exact")
sf = SummaryFitter(P.G, P.fitb, P.pairs)
bt0 = P.fitb[0]
n_ep = 2 * dec.chunk  # two chunks
bt = type(bt0)(
    **{
        k: (
            v[:, :n_ep]
            if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == bt0.real.shape[1]
            else v
        )
        for k, v in bt0.__dict__.items()
    }
)
steps = int(bt.real.shape[0]) * 2
dec.set_summary(None)
g = sf.from_words(dec)
K, dz = P.G.K, sf.dz


def counts():
    dec.set_summary(None)
    dec.decode(bt, None, preds=False, counts=_empty(D))


def joint():
    dec.set_summary(g, sf.Phi)
    st = (torch.zeros(K, device="cuda"), torch.zeros(K, dz, device="cuda"))
    dec.decode(bt, st, preds=False)


def joint_ev():
    dec.set_summary(g, sf.Phi)
    st = (torch.zeros(K, device="cuda"), torch.zeros(K, dz, device="cuda"))
    M = sf.Phi @ g.Wb
    acc = (torch.zeros(2 * D.U, 2 * D.U, device="cuda"), torch.zeros(2 * D.U, dz, device="cuda"), M)
    dec.decode(bt, st, preds=False, event_acc=acc)


def fwd():
    dec.set_summary(g, sf.Phi)
    acc = [0.0, 0]
    dec.decode(bt, ll_out=acc)


torch.manual_seed(0)
dec.VB = 0.3 * torch.randn(2 * D.U, sf.dz, device="cuda")
for name, fn in (
    ("words-only exact counts", counts),
    ("joint posterior sums", joint),
    ("joint + event sums", joint_ev),
    ("forward only", fwd),
):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    fn()
    torch.cuda.synchronize()
    print(
        f"PROFMAIN {name}: {1000 * (time.time() - t0) / steps:.2f} ms per sentence step "
        f"({steps} steps)",
        flush=True,
    )
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    ka = prof.key_averages()
    gpu = sum(e.self_device_time_total for e in ka) / 1000
    print(
        f"PROFMAIN {name}: GPU busy {gpu / steps:.2f} ms per step (sum of kernel times)", flush=True
    )
    print(ka.table(sort_by="self_device_time_total", row_limit=12), flush=True)
    print(ka.table(sort_by="self_cpu_time_total", row_limit=12), flush=True)
    del prof, ka
