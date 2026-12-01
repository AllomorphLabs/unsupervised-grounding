"""Profile (decision 32): where does a real split trial's GPU time go, and how long is the GPU idle?

Loads a real split step's data (grid pair 0 of pilot-grid-lured, a tuning pair; as
runs/queue/split_profile.py, entry 91), runs one ``fit_latent`` from a saved summary model under
the PyTorch profiler, and prints the wall time, the time the GPU spent running kernels, the
operations taking most CPU time (forced waits show up as cudaStreamSynchronize or as the
operation that waited) and the kernels taking most GPU time.

    uv run python scripts/diagnostics/split_gpu_profile.py
"""

import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from grounding.align.decipher import (
    DecipherConfig,
    Gauss,
    GridDecipherer,
    make_batches,
    sample,
    standardise,
)
from grounding.align.latent import fit_latent, prune
from grounding.models.train import load_model
from grounding.runs.record import read_record

R = Path(__file__).resolve().parents[2]
pair = R / "runs/pilot-grid-lured/pair-000"
cfg = DecipherConfig.from_yaml(R / "configs/pilot-grid-decipher-split.yaml")
D = GridDecipherer(pair, cfg, "cuda")
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, "cuda")
batches = make_batches(D.lang, eps["fit"], cfg, lm, "cuda")
standardise(batches)
del lm
z = torch.cat([b.z[b.real] for b in batches])
views, prior = prune(*D.unit_prior())
print(f"N={len(z)}, D={z.shape[1]}, K={len(views)}", flush=True)
st = torch.load(pair / "align/decipher-split/finalist-3.pt", weights_only=False)
Wb, A, pairs = st["gauss"]
g = Gauss(Wb.cuda(), A.cuda(), None if pairs is None else pairs.cuda())
fit_latent(z, views, prior, iterations=5, restarts=1, init=g, jitter=0.0)  # warm up
torch.cuda.synchronize()
t0 = time.perf_counter()
f = fit_latent(z, views, prior, iterations=60, restarts=1, init=g, jitter=0.0)
torch.cuda.synchronize()
plain = time.perf_counter() - t0
print(f"one fit_latent, not profiled: {plain:.2f}s, {f.iterations} iterations", flush=True)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    t0 = time.perf_counter()
    f = fit_latent(z, views, prior, iterations=60, restarts=1, init=g, jitter=0.0)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
ev = prof.key_averages()
gpu = sum(e.self_device_time_total for e in ev) / 1e6
print(f"profiled: wall {wall:.2f}s, GPU kernels {gpu:.2f}s ({gpu / wall:.0%} busy)")
print(ev.table(sort_by="self_cpu_time_total", row_limit=25, max_name_column_width=50))
print(ev.table(sort_by="self_device_time_total", row_limit=15, max_name_column_width=50))
