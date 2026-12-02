"""Check (decision 47): the graphed language-model training step: how much faster, does it
reproduce itself, and are its losses in line with the plain step's?

Trains a tuning pair's language model (grid pair 1 of pilot-grid-facts) with the frozen training
config (deterministic) for a few hundred steps: once with the plain step and twice with the graphed
one, into scratch folders. Reports milliseconds a step (timed over the steps after the first
evaluation, so recording the graphs is included once), the training and held-out losses, and
whether the two graphed runs agree bit for bit. The graphed step draws its sentence ends from
another random stream, so its losses are expected to differ from the plain step's as another seed
would, not to match.

    uv run python scripts/diagnostics/train_graphed_check.py [steps]
"""

import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

import grounding.models.train as T

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 600
R = Path(__file__).resolve().parents[2]
pair = R / "runs/pilot-grid-facts/pair-001"
base = T.ModelsConfig.from_yaml(R / "configs/lang-50k-steps.yaml")
scratch = R / "runs/scratch/train-graphed"


def run(label, graphed):
    cfg = replace(
        base, train=replace(base.train, steps=steps, eval_every=steps - 1, graphed=graphed)
    )
    out = scratch / label
    shutil.rmtree(out, ignore_errors=True)
    t = time.perf_counter()
    s = T.train(pair, "lang", cfg, "cuda", out=out)
    wall = time.perf_counter() - t
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    # Steps between the first and last evaluation, timed by the metrics' own clock (one
    # evaluation, the last, falls inside: keep the steps many).
    ms = (
        1000
        * 60
        * (rows[-1]["minutes"] - rows[0]["minutes"])
        / (rows[-1]["step"] - rows[0]["step"])
    )
    state = torch.load(out / "model.pt", map_location="cpu", weights_only=True)["state"]
    print(
        f"{label}: {ms:.1f} ms a step; training loss {rows[-1]['train_loss']:.4f}, "
        f"validation {rows[-1]['validation_loss']:.4f}, held-out {s['held_out_loss']:.4f} "
        f"({wall:.0f}s in all)",
        flush=True,
    )
    return state, s["held_out_loss"]


plain = run("plain", False)
g1 = run("graphed-1", True)
g2 = run("graphed-2", True)
same = g1[1] == g2[1] and all(torch.equal(g1[0][k], g2[0][k]) for k in g1[0])
print(f"graphed runs reproducible: {same}")
shutil.rmtree(scratch, ignore_errors=True)
