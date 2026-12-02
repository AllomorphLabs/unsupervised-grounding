"""Check (decision 32): does the sampler kernel (``grounding.models.sampler_kernel``) give the
plain sampler's samples bit for bit, and how much faster is it?

Loads a tuning pair's joint frame model (grid pair 1 of pilot-grid-facts) and draws next frames
for 8,192 rows from random contexts and from the contexts of real frame histories, each with two
generator seeds, both directly and repeated four times per context (as the filter draws them).
Compares the kernel with the plain sampler: every sampled value, and (in a debug run) every
hidden unit of both layers. On a difference, reports the first value that differs and which
units differ, by the value at which each is computed, to locate the product at fault. Then times
both through the CUDA graph the search uses. Exits with an error if anything differs.

    uv run python scripts/diagnostics/sampler_kernel_exact.py [pair]
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from grounding.data.load import load_obs
from grounding.models import (
    sampler_kernel,
    sampler_kernel4,
    sampler_kernel5,
    sampler_kernel6,
    sampler_kernel8,
    sampler_kernel9,
    sampler_kernel10,
)
from grounding.models.train import load_model

R = Path(__file__).resolve().parents[2]
pair = (
    Path(sys.argv[1])
    if len(sys.argv) > 1 and sys.argv[1] not in ("3", "4", "5", "6", "8", "9", "10")
    else None
)
pair = pair or R / "runs/pilot-grid-facts/pair-001"
version = next(
    (int(a) for a in sys.argv[1:] if a in ("3", "4", "5", "6", "8", "9", "10")), 3
)  # which kernel
sample_kernel = {
    3: sampler_kernel,
    4: sampler_kernel4,
    5: sampler_kernel5,
    6: sampler_kernel6,
    8: sampler_kernel8,
    9: sampler_kernel9,
    10: sampler_kernel10,
}[version].sample_kernel
fm = load_model(pair / "models/obs-joint", "cuda")
fm.eval()
j = fm.joint
d = fm.frame_size
width = fm.embed.weight.shape[0]
n = 8192
print(f"{pair.name}: frame size {d}, hidden {j.l1.weight.shape[0]}", flush=True)


def plain(h, seed, repeat=1):
    """The plain sampler's loop (``FrameModel._sample_eager``), also returning its hidden units."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    h = h.repeat_interleave(repeat, 0)
    m = h.shape[0]
    with torch.no_grad():
        x = torch.zeros(m, d, device="cuda")
        c1, c2, co = j.c1(h), j.c2(h), j.co(h)
        plan, wo = fm._sample_plan()
        a1 = torch.zeros(m, j.l1.weight.shape[0], device="cuda")
        a2 = torch.zeros(m, j.l2.weight.shape[0], device="cuda")
        for v in range(d):
            g1, w1g, b1g, g2, w2g, b2g = plan[v]
            if g1 is not None:
                a1[:, g1] = F.gelu(x @ w1g.T + b1g + c1[:, g1])
            if g2 is not None:
                a2[:, g2] = F.gelu(a1 @ w2g.T + b2g + c2[:, g2])
            logit = a2 @ wo[v] + j.out.bias[v] + co[:, v]
            x[:, v] = (torch.rand(m, device="cuda", generator=g) < torch.sigmoid(logit)).float()
    return x, a1, a2


contexts = {
    f"random {s}": torch.randn(
        n, width, device="cuda", generator=torch.Generator("cuda").manual_seed(s)
    )
    for s in range(2)
}
# Copies of one context, as particles after resampling (each context 4 times, as in the filter,
# where about 1 row in 15 has a distinct context).
contexts["copies"] = contexts["random 1"][: n // 4].repeat_interleave(4, 0).contiguous()
obs = load_obs(pair / "data")
if obs.frames.shape[1] == d:
    frames = torch.as_tensor(np.asarray(obs.frames[: 64 * 20], dtype=np.float32), device="cuda")
    with torch.no_grad():
        real = fm.context(frames.reshape(64, 20, -1)).reshape(-1, width)
    contexts["real"] = real.repeat((n + len(real) - 1) // len(real), 1)[:n].contiguous()

plan, _ = fm._sample_plan()
deg1 = torch.full((j.l1.weight.shape[0],), -1)
deg2 = torch.full((j.l2.weight.shape[0],), -1)
for v in range(d):
    if plan[v][0] is not None:
        deg1[plan[v][0].cpu()] = v
    if plan[v][3] is not None:
        deg2[plan[v][3].cpu()] = v

bad = 0
fm.share_context = True
for name, h in contexts.items():
    for seed in (0, 1):
        for repeat in (1, 4):
            hh = h if repeat == 1 else h[: n // 4]
            x0, a10, a20 = plain(hh, seed, repeat)
            g = torch.Generator(device="cuda").manual_seed(seed)
            x1, a11, a21 = sample_kernel(fm, hh, g, repeat, debug=True)
            torch.cuda.synchronize()
            ok = torch.equal(x0, x1) and torch.equal(a10, a11) and torch.equal(a20, a21)
            bad += not ok
            line = f"{name} seed {seed} repeat {repeat}: {'identical' if ok else 'DIFFERENT'}"
            if not ok:
                cols = (x0 != x1).any(0).nonzero().flatten()
                line += f"; first value differing {int(cols[0]) if len(cols) else None}"
                u1 = (a10 != a11).any(0).nonzero().flatten().cpu()
                u2 = (a20 != a21).any(0).nonzero().flatten().cpu()
                line += f"; first-layer units differing {len(u1)}"
                if len(u1):
                    line += f" (first computed at value {int(deg1[u1].min())})"
                line += f"; second-layer units differing {len(u2)}"
                if len(u2):
                    line += f" (first computed at value {int(deg2[u2].min())})"
            print(line, flush=True)


def timing(kernel, reps=20, name="random 0"):
    fm.sampler_kernel, fm.use_graph = (version if kernel else False), True
    fm.__dict__.pop("_graphs", None)
    g = torch.Generator(device="cuda").manual_seed(0)
    h = contexts[name][: n // 4]
    for _ in range(3):
        fm.sample_next(h, g, repeat=4)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fm.sample_next(h, g, repeat=4)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / reps


# The graph path must give the same samples as the direct one.
fm.sampler_kernel, fm.use_graph = version, True
fm.__dict__.pop("_graphs", None)
h = contexts["random 0"][: n // 4]
via_graph = fm.sample_next(h, torch.Generator(device="cuda").manual_seed(5), repeat=4)
direct = plain(h, 5, 4)[0]
same = torch.equal(via_graph, direct)
bad += not same
print(f"through the graph: {'identical' if same else 'DIFFERENT'}", flush=True)
for name in ("random 0", "copies", "real"):
    for _ in range(2):
        p, k = timing(False, name=name), timing(True, name=name)
        print(f"{name}: plain {p:.1f} ms a call, kernel {k:.1f} ms ({p / k:.2f}x)", flush=True)
if bad:
    sys.exit(f"{bad} comparisons differ")
print("all identical")
