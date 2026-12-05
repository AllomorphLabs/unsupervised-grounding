"""Check (decision 32): does a co-occurrence control fit come out bit for bit the same with the
speed switches on (every switch, off explicitly)?

Fits the control (``configs/grid-frozen-v2-cooccurrence.yaml``) on grid pair 1 of pilot-grid-facts
(a tuning pair), first matching, for a few iterations, with exact object inference from the
middle (as the frozen search's later variants), once with the switches off and once on, and
compares every iteration's log-likelihood and the learned state (every tensor). Later iterations
draw frames never counted as sources, so this covers the counted frames' search for them. GPU.

    uv run python scripts/diagnostics/cooccurrence_fit_exact.py [iterations] [pair]

``pair``: another pair (e.g. the rehearsal grid world, for the main worlds' shapes).
"""

import hashlib
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, make_batches, make_fit, sample
from grounding.runs.record import read_record

R = Path(__file__).resolve().parents[2]
pair = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "runs/pilot-grid-facts/pair-001"
its = int(sys.argv[1]) if len(sys.argv) > 1 else 8
cfg = DecipherConfig.from_yaml(R / "configs/grid-frozen-v2-cooccurrence.yaml")
cfg = replace(cfg, iterations=its, exact_objects_from=its // 2)
if "edits" in sys.argv[3:]:  # the second variant's edit proposals too
    cfg = replace(cfg, edit_proposals=True, edit_things="movers")


def digest(x, h):
    if isinstance(x, torch.Tensor):
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(x, dict):
        for k in sorted(x):
            h.update(k.encode())
            digest(x[k], h)
    elif isinstance(x, (list, tuple)):
        for y in x:
            digest(y, h)


def fit(on: bool):
    for e in (
        "GROUNDING_CALL_GRAPHS",
        "GROUNDING_SMOOTH_FAST",
        "GROUNDING_DEDUPE",
        "GROUNDING_LOGNEXT_KERNEL",
        "GROUNDING_PREFIX",
        "LATENT_ROWS",
    ):
        os.environ[e] = "1" if on else "0"  # (most are on by default: off must be explicit)
    D = GridDecipherer(pair, cfg, "cuda")
    eps = sample(D.lang, read_record(pair / "data").seed, cfg)
    batches = make_batches(D.lang, eps["fit"], cfg, None, "cuda")
    f = make_fit(D, sorted(D.matchings(), key=D.count_mismatch)[0])
    lines = []
    torch.cuda.synchronize()
    t = time.perf_counter()
    f.fit(batches, log=lines.append)
    torch.cuda.synchronize()
    h = hashlib.sha256()
    digest(f.learned(), h)
    return [ln.split(" (")[0] for ln in lines], h.hexdigest()[:16], time.perf_counter() - t


off = fit(False)
on = fit(True)
same = off[0] == on[0] and off[1] == on[1]
print(f"off: {off[1]} {off[2]:.1f}s; on: {on[1]} {on[2]:.1f}s; last {on[0][-1].strip()}")
print("identical" if same else f"DIFFERENT\noff {off[0]}\non  {on[0]}")
sys.exit(0 if same else 1)
