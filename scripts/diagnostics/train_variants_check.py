"""Check training options against the committed training: bit for bit, or within the spread
between training seeds.

Trains a pair's model (stream ``lang`` or ``obs``) for a few steps with its frozen config into a
scratch folder, once per variant, and compares each variant with the first (the committed
training at the pair's own seed). A variant is a label and settings:

- ``fill``: deterministic mode's NaN fill of new memory, on (the committed behaviour);
- ``seed+K``: another training seed (the pair's seed plus K), for the spread between seeds;
- ``graphed``: the graphed step; ``packed``: episodes packed end to end (language models).

Reports milliseconds a step, the losses, and whether each variant's weights equal the first's bit
for bit.

    uv run python scripts/diagnostics/train_variants_check.py PAIR STREAM STEPS VARIANT,VARIANT,...

A variant is ``+``-joined settings, e.g. ``fill,plain,seed+1,seed+2,graphed``.
"""

import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

import grounding.models.train as T

pair, stream, steps = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
variants = sys.argv[4].split(",")
R = Path(__file__).resolve().parents[2]
cfg_path = {"lang": "configs/lang-50k-steps.yaml"}.get(stream)
if cfg_path is None:
    cfg_path = sys.argv[5] if len(sys.argv) > 5 else "configs/grid-frame-model.yaml"
base = T.ModelsConfig.from_yaml(R / cfg_path)
scratch = R / "runs/scratch/train-variants"
seed_fn = T.training_seed


def run(label):
    opts = label.split("+")
    T.FILL_UNINITIALISED = "fill" in opts
    # "seed+K" splits into "seed" and "K"
    shift = next((int(opts[i + 1]) for i, o in enumerate(opts) if o == "seed"), 0)
    T.training_seed = lambda root, s: seed_fn(root, s) + shift
    tc = replace(
        base.train,
        steps=steps,
        eval_every=steps - 1,
        graphed="graphed" in opts,
        packed="packed" in opts,
    )
    out = scratch / label.replace("+", "_")
    shutil.rmtree(out, ignore_errors=True)
    t = time.perf_counter()
    s = T.train(pair, stream, replace(base, train=tc), "cuda", out=out)
    wall = time.perf_counter() - t
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    ms = (
        60000
        * (rows[-1]["minutes"] - rows[0]["minutes"])
        / max(1, rows[-1]["step"] - rows[0]["step"])
    )
    state = torch.load(out / "model.pt", map_location="cpu", weights_only=True)["state"]
    shutil.rmtree(out, ignore_errors=True)
    return state, rows[-1], s, ms, wall


first = None
for v in variants:
    state, row, s, ms, wall = run(v)
    same = ""
    if first is None:
        first = state
    else:
        same = "identical" if all(torch.equal(first[k], state[k]) for k in first) else "differs"
    print(
        f"{v}: {ms:.1f} ms a step; training loss {row['train_loss']:.4f}, validation "
        f"{row['validation_loss']:.4f}, held-out {s['held_out_loss']:.4f} ({wall:.0f}s) {same}",
        flush=True,
    )
