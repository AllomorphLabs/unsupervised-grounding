"""Check (decision 32): does a speed option leave language-model training bit for bit the same,
and is training itself reproducible?

Trains a tuning pair's language model (grid pair 1 of pilot-grid-facts) for a few steps with the
frozen training config, twice with the option off (is training reproducible on this device?) and
once with it on, each into a scratch folder, and compares the saved weights and losses bit for
bit. On the GPU it also times the steps and reports how busy the GPU was during a profiled run.

Option: ``host_anchors`` (the summary's sentence ends found from the batch's own copy in the
computer's memory, so a step needn't wait for the GPU mid-way).

    uv run python scripts/diagnostics/train_exact.py cpu 20
    uv run python scripts/diagnostics/train_exact.py cuda 300
    uv run python scripts/diagnostics/train_exact.py cuda 300 deterministic
"""

import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

import grounding.models.train as T

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
det = len(sys.argv) > 3 and sys.argv[3] == "deterministic"  # training in deterministic mode
R = Path(__file__).resolve().parents[2]
pair = R / "runs/pilot-grid-facts/pair-001"
cfg = T.ModelsConfig.from_yaml(R / "configs/lang-50k-steps.yaml")
cfg = replace(cfg, train=replace(cfg.train, steps=steps, eval_every=10**9, deterministic=det))
scratch = R / "runs/scratch" / f"train-exact-{dev}{'-det' if det else ''}"


def run(label, host_anchors, prof=False):
    T.HOST_ANCHORS = host_anchors
    out = scratch / label
    shutil.rmtree(out, ignore_errors=True)
    if prof:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            s = T.train(pair, "lang", cfg, dev, out=out)
        busy = sum(e.self_device_time_total for e in p.key_averages()) / 1e6
        print(f"{label}: {s['minutes'] * 60:.1f}s wall, GPU busy {busy:.1f}s", flush=True)
        print(p.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))
        return None
    t = time.perf_counter()
    s = T.train(pair, "lang", cfg, dev, out=out)
    wall = time.perf_counter() - t
    saved = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    print(
        f"{label}: {1000 * s['minutes'] * 60 / steps:.1f} ms a step (incl. evaluation), "
        f"held-out loss {s['held_out_loss']!r}, {wall:.0f}s",
        flush=True,
    )
    return saved["state"], s["held_out_loss"]


def same(a, b):
    return a[1] == b[1] and all(torch.equal(a[0][k], b[0][k]) for k in a[0])


off1 = run("off-1", False)
off2 = run("off-2", False)
on = run("on", True)
print(f"training reproducible (off vs off): {same(off1, off2)}")
print(f"option exact (off vs on): {same(off1, on)}")
if dev == "cuda":
    run("profile-off", False, prof=True)
    run("profile-on", True, prof=True)
shutil.rmtree(scratch, ignore_errors=True)
