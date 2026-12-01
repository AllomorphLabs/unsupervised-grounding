"""Check (decision 32): do the current ``fit_latent`` and ``split_moves`` give bit for bit what the
committed ones give, and how much faster are they?

Loads ``src/grounding/align/latent.py`` as committed at a git revision (default HEAD) beside the
working copy, runs both on the same synthetic data (a real split step's sizes by default: entry
115), and compares every number returned.

    uv run python scripts/diagnostics/latent_exact.py [cpu|cuda] [N] [K] [revision]
"""

import importlib.util
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from grounding.align import latent as new
from grounding.align.decipher import Gauss

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 13503
K = int(sys.argv[3]) if len(sys.argv) > 3 else 23183
rev = sys.argv[4] if len(sys.argv) > 4 else "HEAD"
src = subprocess.run(
    ["git", "show", f"{rev}:src/grounding/align/latent.py"], capture_output=True, text=True
).stdout
path = Path(tempfile.mkdtemp()) / "latent_committed.py"
path.write_text(src, encoding="utf-8")
spec = importlib.util.spec_from_file_location("latent_committed", path)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

D, F = 64, 33
gen = torch.Generator().manual_seed(0)
views = (torch.rand(K, F, generator=gen) < 0.3).float()
prior = torch.rand(K, generator=gen)
prior /= prior.sum()
W = torch.randn(F, D, generator=gen)
W[[3, 7, 11]] *= 4  # facts with large effects, so placing them gains a lot
idx = torch.multinomial(prior, N, replacement=True, generator=gen)
z = views[idx] @ W + torch.randn(N, D, generator=gen)
Wb = torch.cat([W, torch.zeros(1, D)])
Wb[[3, 7, 11]] = 0  # three facts with no effect, for the split moves to place
z, views, prior, Wb = z.to(dev), views.to(dev), prior.to(dev), Wb.to(dev)
start = Gauss(Wb, torch.eye(D, device=dev))


def run(m):
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    f = m.fit_latent(z, views, prior, iterations=60, restarts=1, init=start, jitter=0.0)
    s = m.split_moves(
        z,
        views,
        prior,
        start,
        dims=[3, 7, 11],
        directions=2,
        iterations=20,
        rounds=2,
        orders=3,
        log=lambda s: None,
    )
    if dev == "cuda":
        torch.cuda.synchronize()
    return (f, s), time.perf_counter() - t0


def same(a, b):
    return (
        a.loglik == b.loglik
        and a.iterations == b.iterations
        and torch.equal(a.gauss.Wb, b.gauss.Wb)
        and torch.equal(a.gauss.A, b.gauss.A)
    )


(fo, so), to = run(old)
(fn, sn), tn = run(new)
(fo2, so2), to2 = run(old)
print(f"committed run twice: fit identical {same(fo, fo2)}, split identical {same(so, so2)}")
ok = same(fo, fn) and same(so, sn)
print(f"fit_latent: bit-identical {same(fo, fn)} ({fo.loglik:.6f}, {fo.iterations} iterations)")
print(f"split_moves: bit-identical {same(so, sn)} ({so.loglik:.6f})")
print(f"time: committed {min(to, to2):.1f}s, current {tn:.1f}s ({min(to, to2) / tn:.2f}x)")
print("PASS" if ok else "FAIL")
