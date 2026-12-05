"""Check (decision 46): do the world models train in deterministic mode, and reproduce bit for bit?

Trains a grid-video world model (grid pair 1 of pilot-grid-facts) and a state-vector one (lured
pair 0 of pilot-lured) for a few steps twice each with their frozen training configs, into
scratch folders, and compares the saved weights. Exits with an error if training fails or the
two runs differ.

    uv run python scripts/diagnostics/train_obs_det.py [steps]
"""

import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

import grounding.models.train as T

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
R = Path(__file__).resolve().parents[2]
bad = 0
for label, pair, config in (
    ("grid", R / "runs/pilot-grid-facts/pair-001", R / "configs/grid-frame-model.yaml"),
    ("state", R / "runs/pilot-lured/pair-000", R / "configs/state-frame-model.yaml"),
):
    cfg = T.ModelsConfig.from_yaml(config)
    assert cfg.train.deterministic
    cfg = replace(cfg, train=replace(cfg.train, steps=steps, eval_every=10**9))
    states = []
    for run in (1, 2):
        out = R / "runs/scratch" / f"obs-det-{label}-{run}"
        shutil.rmtree(out, ignore_errors=True)
        t = time.perf_counter()
        s = T.train(pair, "obs", cfg, "cuda", out=out)
        saved = torch.load(out / "model.pt", map_location="cpu", weights_only=True)["state"]
        states.append(saved)
        print(
            f"{label} run {run}: {1000 * (time.perf_counter() - t) / steps:.1f} ms a step "
            f"(incl. evaluation), held-out loss {s['held_out_loss']!r}",
            flush=True,
        )
        shutil.rmtree(out, ignore_errors=True)
    same = all(torch.equal(states[0][k], states[1][k]) for k in states[0])
    bad += not same
    print(f"{label}: reproducible {same}", flush=True)
if bad:
    sys.exit(f"{bad} differ")
print("all reproducible")
