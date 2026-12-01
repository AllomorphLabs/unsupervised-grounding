"""Check (decision 32): is the restructured ``latent._loglik`` bit-identical to the committed one?

Compares the current function with the committed formula (copied below) on random data at a real
split step's sizes (N=13,503 summaries, K=23,183 unit views, D=64; split-profile, entry 115), at
temperature 1 and while annealing, and times both.

    uv run python scripts/diagnostics/loglik_exact.py [cpu|cuda] [N]
"""

import sys
import time

import torch

from grounding.align.decipher import Gauss
from grounding.align.latent import _loglik


def committed(z, views, logp, g, chunk, temp=1.0):
    M = g.mean(views)
    MA = M @ g.A
    m2 = (MA * MA).sum(1)
    total = torch.zeros((), dtype=torch.float64, device=z.device)
    R_sum = torch.zeros(len(views), device=z.device)
    RZ = torch.zeros(len(views), z.shape[1], device=z.device)
    for i in range(0, len(z), chunk):
        zc = z[i : i + chunk]
        ZA = zc @ g.A
        d2 = (ZA * ZA).sum(1, keepdim=True) - 2 * ZA @ MA.T + m2[None]
        lp = logp[None] - 0.5 * d2 + g.norm
        ll = torch.logsumexp(lp, 1)
        total = total + ll.sum().double()
        lpt = logp[None] - 0.5 * d2 / temp
        r = torch.exp(lpt - torch.logsumexp(lpt, 1, keepdim=True))
        R_sum += r.sum(0)
        RZ += r.T @ zc
    return float(total) / len(z), R_sum, RZ


dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 13503
K, D, F = 23183, 64, 33
gen = torch.Generator().manual_seed(0)
z = (torch.randn(N, D, generator=gen) * 2).to(dev)
views = (torch.rand(K, F, generator=gen) < 0.3).float().to(dev)
prior = torch.rand(K, generator=gen).to(dev)
logp = torch.log(prior / prior.sum())
Wb = (torch.randn(F + 1, D, generator=gen) * 0.5).to(dev)
A = torch.linalg.inv(torch.linalg.cholesky(torch.eye(D) * 1.5 + 0.1)).T.to(dev)
g = Gauss(Wb, A, None)
ok = True
for temp in (1.0, 1.9):
    a = committed(z, views, logp, g, 2048, temp)
    b = _loglik(z, views, logp, g, 2048, temp)
    same = a[0] == b[0] and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    ok &= same
    print(f"temp {temp}: bit-identical {same}")


def timed(f, temp):
    for _ in range(2):
        f(z, views, logp, g, 2048, temp)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        f(z, views, logp, g, 2048, temp)
    if dev == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / 5


tc, tn = timed(committed, 1.0), timed(_loglik, 1.0)
print(f"temp 1: committed {tc * 1000:.0f} ms, new {tn * 1000:.0f} ms ({tc / tn:.2f}x)")
print("PASS" if ok else "FAIL")
