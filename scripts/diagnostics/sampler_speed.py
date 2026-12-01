"""Benchmark (decision 32): the frame model's sampler as trained ("plain") against sorted by
degree ("degree"), both recorded as CUDA graphs as in a real fit, at a real filter step's size
(8,192 candidates), on grid pair 1's frame model (a tuning pair). Also the share of sampled values
that agree, with the same random draws.

    uv run python scripts/diagnostics/sampler_speed.py
"""

import time
from pathlib import Path

import torch

from grounding.models.train import load_model

R = Path(__file__).resolve().parents[2]
fm = load_model(R / "runs/pilot-grid-facts/pair-001/models/obs-joint", "cuda")
fm.use_graph = True
h = torch.randn(8192, fm.joint.c1.in_features, device="cuda", generator=torch.Generator("cuda"))
out, times = {}, {}
for order in ("plain", "degree", "plain", "degree"):
    fm.sampler_order = order
    gen = torch.Generator(device="cuda").manual_seed(5)
    fm.sample_next(h, gen)  # record the graph
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        x = fm.sample_next(h, gen)
    torch.cuda.synchronize()
    times.setdefault(order, []).append((time.perf_counter() - t0) / 20)
    out[order] = fm.sample_next(h, torch.Generator(device="cuda").manual_seed(9))
for order, ts in times.items():
    print(f"{order}: {1000 * min(ts):.1f} ms a call")
print(
    f"speed-up {min(times['plain']) / min(times['degree']):.2f}x;"
    f" values agreeing with the same draws {(out['plain'] == out['degree']).float().mean():.6f}"
)
