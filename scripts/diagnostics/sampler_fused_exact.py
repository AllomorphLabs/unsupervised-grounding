"""Check (decision 32): does the fused frame sampler give the plain sampler's samples bit for bit,
and how much faster is it?

Loads a tuning pair's joint frame model (grid pair 1 of pilot-grid-facts) and draws next frames
for many contexts with the same generator seeds: from random contexts, and from the contexts of
real frame histories. Compares the plain loop (``sampler_fused = False``) with the fused one,
each run directly and through the CUDA graph the search uses, then times both through the graph.
Exits with an error if any sample differs.

    uv run python scripts/diagnostics/sampler_fused_exact.py [pair] [rows]
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from grounding.data.load import load_obs
from grounding.models.train import load_model

R = Path(__file__).resolve().parents[2]
pair = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "runs/pilot-grid-facts/pair-001"
rows = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
fm = load_model(pair / "models/obs-joint", "cuda")
fm.eval()
width = fm.embed.weight.shape[0]
print(f"{pair.name}: frame size {fm.frame_size}, width {width}, {rows} rows", flush=True)

contexts = [
    torch.randn(rows, width, device="cuda", generator=torch.Generator("cuda").manual_seed(s))
    for s in range(3)
]
obs = load_obs(pair / "data")
if obs.frames.shape[1] == fm.frame_size:  # contexts of real frame histories, 64 of 20 frames
    frames = torch.as_tensor(np.asarray(obs.frames[: 64 * 20], dtype=np.float32), device="cuda")
    with torch.no_grad():
        real = fm.context(frames.reshape(64, 20, -1)).reshape(-1, width)
    contexts.append(real.repeat((rows + len(real) - 1) // len(real), 1)[:rows].contiguous())


def draw(h, seed, fused, graph):
    fm.sampler_fused, fm.use_graph = fused, graph
    fm.__dict__.pop("_graphs", None)
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = [fm.sample_next(h, g) for _ in range(3)]  # successive calls share the generator
    torch.cuda.synchronize()
    return torch.stack(out)


bad = 0
for i, h in enumerate(contexts):
    for seed in (0, 1):
        ref = draw(h, seed, fused=False, graph=False)
        for fused, graph in ((False, True), (True, False), (True, True)):
            got = draw(h, seed, fused, graph)
            same = torch.equal(ref, got)
            bad += not same
            ones = float(ref.mean())
            print(
                f"context {i} seed {seed} fused={fused} graph={graph}: "
                f"{'identical' if same else 'DIFFERENT'} (share of ones {ones:.3f})",
                flush=True,
            )


def timing(fused, reps=20):
    fm.sampler_fused, fm.use_graph = fused, True
    fm.__dict__.pop("_graphs", None)
    g = torch.Generator(device="cuda").manual_seed(0)
    h = contexts[-1]
    for _ in range(3):
        fm.sample_next(h, g)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fm.sample_next(h, g)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / reps


for _ in range(2):
    plain, fused = timing(False), timing(True)
    speed = plain / fused
    print(f"through the graph: plain {plain:.1f} ms a call, fused {fused:.1f} ms ({speed:.2f}x)")
if bad:
    sys.exit(f"{bad} comparisons differ")
print("all identical")
