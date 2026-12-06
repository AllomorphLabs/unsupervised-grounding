"""Every pass kind on one fit batch of a pair, fused, saved for a bit-for-bit comparison of kernel
versions (scratch); also times each pass. python ref_passes.py PAIR CONFIG SUPPORT CANCEL OUT.pt"""

import sys
import time
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer
from grounding.align.exact.estep import _empty
from grounding.align.exact.search import new_fit, prepare
from grounding.align.exact.summary import SummaryFitter

pair, config, support, cancel, out = sys.argv[1:6]
D = GridDecipherer(Path(pair), DecipherConfig.from_yaml(Path(config)), "cuda")
P = prepare(
    D,
    support_cache=Path(support),
    cancel=torch.load(cancel, weights_only=False),
    log=lambda s: None,
)
m = sorted(D.matchings(), key=D.count_mismatch)[0]
f, dec = new_fit(P, m, sampler="v2", fused=True, cache=False, estep="exact")
sf = SummaryFitter(P.G, P.fitb, P.pairs)
bt = P.fitb[0]
dec.set_summary(None)
g = sf.from_words(dec)
torch.manual_seed(0)
dec.VB = 0.3 * torch.randn(
    2 * D.U, sf.dz, device="cuda"
)  # event effects on, so the event paths run too
K, dz, U2 = P.G.K, sf.dz, 2 * D.U
res, times = {}, {}


def timed(name, fn):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    r = fn()
    torch.cuda.synchronize()
    times[name] = time.time() - t0
    res[name] = r


def counts():
    dec.set_summary(None)
    acc = _empty(D)
    dec.decode(bt, None, preds=False, counts=acc)
    return {k: v.clone() for k, v in acc.items()}


def joint():
    dec.set_summary(g, sf.Phi)
    st = (torch.zeros(K, device="cuda"), torch.zeros(K, dz, device="cuda"))
    M = sf.Phi @ g.Wb
    acc = (torch.zeros(U2, U2, device="cuda"), torch.zeros(U2, dz, device="cuda"), M)
    dec.decode(bt, st, preds=False, event_acc=acc)
    return {"st0": st[0], "st1": st[1], "A0": acc[0], "A1": acc[1]}


def ll():
    dec.set_summary(g, sf.Phi)
    v = torch.zeros(bt.real.shape[1], dtype=torch.float64, device="cuda")
    dec.decode(bt, ll_eps=v)
    return {"ll": v}


for n, fn in (("counts", counts), ("joint+event", joint), ("forward ll", ll)):
    timed(n, fn)
torch.save({k: {kk: vv.cpu() for kk, vv in v.items()} for k, v in res.items()}, out)
print("REFPASS times", {k: round(v, 2) for k, v in times.items()}, flush=True)
