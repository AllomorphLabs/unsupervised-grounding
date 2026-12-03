"""Check (decision 32): does ``models.lognext_kernel`` give the edit proposals' frame-model pass
bit for bit, at the filter's shape (6,144 particles x 10 edited frames), both over every row and
computed for a subset of distinct particles then copied out? Prints the number of differing
values and each path's time. GPU only; seconds.

    uv run python scripts/diagnostics/lognext_kernel_exact.py [pair] [particles] [edits]
"""

import sys
import time
from pathlib import Path

import torch

from grounding.models import lognext_kernel as lk
from grounding.models.train import load_model

R_ = Path(__file__).resolve().parents[2]
pair = Path(sys.argv[1]) if len(sys.argv) > 1 else R_ / "runs/pilot-grid-facts/pair-001"
fm = load_model(pair / "models/obs-joint", "cuda")
fm.eval()
d, width = fm.frame_size, fm.embed.weight.shape[0]
# Particles x edited frames, as a full filter batch: 64 episodes x 32 particles, and the world's
# edits per particle (7 on the pilot and main grid worlds); the library's order depends on rows.
R = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
ne = int(sys.argv[3]) if len(sys.argv) > 3 else 7
gen = torch.Generator(device="cuda").manual_seed(0)
bad = 0
for trial in range(3):
    h = torch.randn(R, width, device="cuda", generator=gen) * (1 + trial)
    nxt = (torch.rand(R * ne, d, device="cuda", generator=gen) < 0.05 * (1 + trial)).float()
    with torch.no_grad():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        want_l = fm.next_logits(h.repeat_interleave(ne, 0), nxt)
        want = fm.log_prob_next(h.repeat_interleave(ne, 0), nxt)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        got_l = lk.logits(fm, h, nxt, R * ne)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        n1 = int((got_l != want_l).sum())
        n2 = int((lk.log_prob(got_l, nxt) != want).sum())
        # Distinct particles only: 15% of rows, each copied to 6 or 7 particles.
        U = R * 15 // 100
        src = torch.randint(0, U, (R,), device="cuda", generator=gen)
        hs, ns = h[:U], nxt.reshape(R, ne, d)[:U].reshape(U * ne, d)
        h2, nxt2 = hs[src], ns.reshape(U, ne, d)[src].reshape(R * ne, d)
        want2 = fm.log_prob_next(h2.repeat_interleave(ne, 0), nxt2)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        lu = lk.logits(fm, hs, ns, R * ne).reshape(U, ne, d)[src].reshape(R * ne, d)
        got2 = lk.log_prob(lu, nxt2)
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        n3 = int((got2 != want2).sum())
    bad += n1 + n2 + n3
    print(
        f"trial {trial}: logits differ {n1}/{want_l.numel()}, log probs {n2}/{want.numel()}, "
        f"distinct-rows log probs {n3}/{want2.numel()}; library {1e3 * (t1 - t0):.1f} ms, "
        f"kernel {1e3 * (t2 - t1):.1f} ms, kernel on 15% {1e3 * (t4 - t3):.1f} ms",
        flush=True,
    )
print("identical" if bad == 0 else f"DIFFERENT ({bad} values)")
