"""Check (decision 49): the FlashAttention-style split pass (``latent_flash``) against the stored
one: how far apart, and how much faster? Synthetic data at real sizes (as loglik_profile.py), or
real data from a saved before-split state. GPU; seconds.

    uv run python scripts/diagnostics/loglik_flash_check.py [N:K ...]
"""

import sys
import time

import torch

from grounding.align import latent
from grounding.align.decipher import Gauss
from grounding.align.latent_flash import loglik_flash

sizes = [tuple(int(x) for x in a.split(":")) for a in sys.argv[1:]] or [(13326, 23184)]


def check(N, K):
    D, F = 64, 33
    gen = torch.Generator().manual_seed(0)
    views = (torch.rand(K, F, generator=gen) < 0.3).float().cuda()
    prior = torch.rand(K, generator=gen)
    prior = (prior / prior.sum()).cuda()
    W = torch.randn(F, D, generator=gen)
    idx = torch.multinomial(prior.cpu(), N, replacement=True, generator=gen)
    z = (views.cpu()[idx] @ W + torch.randn(N, D, generator=gen)).cuda()
    g = Gauss(torch.cat([W, torch.zeros(1, D)]).cuda(), torch.eye(D).cuda() * 0.9)
    logp = torch.log(prior.clamp(min=1e-12))

    def timed(f):
        f()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(5):
            out = f()
        torch.cuda.synchronize()
        return out, (time.perf_counter() - t) / 5

    a, ta = timed(lambda: latent._loglik(z, views, logp, g, 2048))
    b, tb = timed(lambda: loglik_flash(z, views, logp, g))

    def rel(x, y):
        return float((x - y).abs().max() / y.abs().max())

    print(f"N {N} K {K}: total {a[0]:.8f} vs {b[0]:.8f} (diff {abs(a[0] - b[0]):.1e}); "
          f"R_sum max rel diff {rel(b[1], a[1]):.1e}; RZ max rel diff {rel(b[2], a[2]):.1e}; "
          f"stored {1000 * ta:.0f} ms, flash {1000 * tb:.0f} ms ({ta / tb:.1f}x)",
          flush=True)  # fmt: skip
for N, K in sizes:
    check(N, K)
