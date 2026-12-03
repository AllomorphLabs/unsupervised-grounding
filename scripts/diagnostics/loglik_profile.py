"""Profile (decision 32): one split-step log-likelihood at a real split step's size, kernel by
kernel (synthetic data, as latent_exact.py makes it). Times the stored-responsibility path
(``_loglik_fused``) and, with LATENT_ROWS=1, the fused row path. GPU; seconds.

    uv run python scripts/diagnostics/loglik_profile.py [N] [K]
"""

import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

from grounding.align import latent
from grounding.align.decipher import Gauss

N = int(sys.argv[1]) if len(sys.argv) > 1 else 13503
K = int(sys.argv[2]) if len(sys.argv) > 2 else 23183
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
for _ in range(3):
    latent._loglik(z, views, logp, g, 2048)
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(10):
    latent._loglik(z, views, logp, g, 2048)
torch.cuda.synchronize()
print(f"rows path {latent._ROWS}: {100 * (time.perf_counter() - t):.1f} ms a call", flush=True)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(5):
        latent._loglik(z, views, logp, g, 2048)
    torch.cuda.synchronize()
ev = prof.key_averages()
tot = sum(e.self_device_time_total for e in ev)
print(f"GPU kernels {tot / 5e3:.1f} ms a call")
for e in sorted(ev, key=lambda e: -e.self_device_time_total)[:12]:
    print(f"  {e.key[:70]:70s} {e.self_device_time_total / 5e3:7.2f} ms {e.count // 5:4d} calls")
