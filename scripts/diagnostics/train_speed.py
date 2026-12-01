"""Benchmark (decision 32): how long does a training step take, for each model of a grid pair?

Runs the real ``train`` for a few hundred steps of each model (the language model and the grid
frame model, with the pilot configs) on grid pair 1 (a tuning pair), into a scratch folder, and
reports milliseconds per step. Run once with the committed code (PYTHONPATH pointing at a
worktree of the commit) and once with a change, to compare.

    uv run python scripts/diagnostics/train_speed.py <scratch folder> [steps]
"""

import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

import grounding
from grounding.models.train import ModelsConfig, train

R = Path(__file__).resolve().parents[2]
pair = R / "runs/pilot-grid-facts/pair-001"
scratch = Path(sys.argv[1])
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
print("code:", grounding.__file__, flush=True)
for stream, path in (
    ("lang", "configs/pilot-lang.yaml"),
    ("obs", "configs/pilot-grid-models.yaml"),
):
    cfg = ModelsConfig.from_yaml(R / path)
    out = scratch / f"speed-{stream}"
    shutil.rmtree(out, ignore_errors=True)
    # Evaluate only at the first and last step, so the time is training steps.
    cfg = replace(cfg, train=replace(cfg.train, steps=steps, eval_every=10**9, max_minutes=600))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    s = train(pair, stream, cfg, out=out)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    print(
        f"{stream}: {steps} steps in {wall:.1f}s, {1000 * wall / steps:.1f} ms per step"
        f" (validation loss {s.get('validation_loss', s.get('best_validation_loss'))})",
        flush=True,
    )

# Where a language-model step's time goes: 60 steps under the profiler (after the run above).
from torch.profiler import ProfilerActivity, profile  # noqa: E402

cfg = ModelsConfig.from_yaml(R / "configs/pilot-lang.yaml")
cfg = replace(cfg, train=replace(cfg.train, steps=60, eval_every=10**9, max_minutes=600))
out = scratch / "speed-lang-profile"
shutil.rmtree(out, ignore_errors=True)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    train(pair, "lang", cfg, out=out)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
ev = prof.key_averages()
gpu = sum(e.self_device_time_total for e in ev) / 1e6
print(f"profiled lang, 60 steps with loading: wall {wall:.1f}s, GPU kernels {gpu:.1f}s")
print(ev.table(sort_by="self_cpu_time_total", row_limit=20, max_name_column_width=45))
print(ev.table(sort_by="self_device_time_total", row_limit=15, max_name_column_width=45))
