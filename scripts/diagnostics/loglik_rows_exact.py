"""Check (decision 32): is ``latent_rows.loglik_rows`` bit-identical to ``latent._loglik_fused``
(the committed split-step log-likelihood), and how much faster?

Random data at a real split step's sizes (N=13,503 summaries, K=23,183 unit views, D=64, 33
features; as ``loglik_exact.py``), and at two other view counts, on the GPU. Compares the total,
the responsibilities' sums and their weighted sums bit for bit, then times both.

    uv run python scripts/diagnostics/loglik_rows_exact.py [N:K ...]

Sizes given as N:K are checked instead (e.g. the main worlds: 13779:122902 for grid video,
27573:241205 for state vectors), whether or not ``applies`` admits them yet.
"""

import sys
import time

import torch

from grounding.align.decipher import Gauss
from grounding.align.latent import _loglik_fused
from grounding.align.latent_rows import applies, loglik_rows

bad = 0
sizes = [tuple(int(x) for x in a.split(":")) for a in sys.argv[1:]]
for N, K in sizes or ((13503, 23183), (13503, 20000), (4100, 9000)):
    D, F = 64, 33
    gen = torch.Generator().manual_seed(K)
    z = (torch.randn(N, D, generator=gen) * 2).cuda()
    views = (torch.rand(K, F, generator=gen) < 0.3).float().cuda()
    prior = torch.rand(K, generator=gen).cuda()
    logp = torch.log(prior / prior.sum())
    Wb = (torch.randn(F + 1, D, generator=gen) * 0.5).cuda()
    A = torch.linalg.inv(torch.linalg.cholesky(torch.eye(D) * 1.5 + 0.1)).T.cuda()
    g = Gauss(Wb, A, None)
    assert applies(2048, K) or sizes
    a = _loglik_fused(z, views, logp, g, 2048)
    b = loglik_rows(z, views, logp, g, 2048)
    same = a[0] == b[0] and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    bad += not same
    print(
        f"N {N} K {K}: {'identical' if same else 'DIFFERENT'} "
        f"(total {a[0]!r} vs {b[0]!r}; R_sum equal {torch.equal(a[1], b[1])})",
        flush=True,
    )

    def timed(f, z=z, views=views, logp=logp, g=g):
        for _ in range(2):
            f(z, views, logp, g, 2048)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            f(z, views, logp, g, 2048)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / 5

    tc, tn = timed(_loglik_fused), timed(loglik_rows)
    print(f"  committed {tc * 1000:.0f} ms, rows {tn * 1000:.0f} ms ({tc / tn:.2f}x)", flush=True)
if bad:
    sys.exit(f"{bad} differ")
print("all identical")
