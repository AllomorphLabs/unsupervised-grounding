"""Profile (decision 32): where does exact object inference (``align.objects``) spend its time?

Builds a fit on grid pair 1 of pilot-grid-facts (a tuning pair): the neural one (agent-only edits
variant, after iteration 8, as ``filter_options_exact.py``) or the co-occurrence control's (first
matching), runs one filter pass over the fit episodes, then times ``exact_frames`` on its paths,
and lists the GPU kernels taking most time. GPU.

    uv run python scripts/diagnostics/smooth_profile.py [neural|control|fresh] [episodes] [pair]

``fresh``: the neural fit for any pair without a language model or checkpoint (no summaries; a
fresh fit for the first matching, edit proposals on, as ``filter_any_exact.py``): for the main
worlds' shapes before their language models exist.
"""

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align.decipher import (
    DecipherConfig,
    GridDecipherer,
    GridMatching,
    make_batches,
    make_fit,
    sample,
    standardise,
)
from grounding.align.objects import exact_frames, objects
from grounding.models.train import load_model
from grounding.runs.record import read_record

kind = sys.argv[1] if len(sys.argv) > 1 else "neural"
episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 256
R = Path(__file__).resolve().parents[2]
pair = Path(sys.argv[3]) if len(sys.argv) > 3 else R / "runs/pilot-grid-facts/pair-001"
if kind == "fresh":
    cfg = replace(
        DecipherConfig.from_yaml(R / "configs/grid-frozen-v2.yaml"),
        edit_proposals=True,
        edit_things="movers",
    )
elif kind == "neural":
    cfg = DecipherConfig.from_yaml(R / "configs/tuning/one-variant-edits.yaml")
else:
    cfg = DecipherConfig.from_yaml(R / "configs/grid-frozen-v2-cooccurrence.yaml")
cfg = replace(cfg, train_episodes=episodes, batch=min(cfg.batch, episodes))
D = GridDecipherer(pair, cfg, "cuda")
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
lm = None if kind != "neural" else load_model(pair / "models" / cfg.lang_model, "cuda")
batches = make_batches(D.lang, eps["fit"], cfg, lm, "cuda")
if kind == "neural":
    standardise(batches)
    summary = json.loads((pair / "align/decipher-split/summary.json").read_text())
    mt = summary["finalists"][1]["matching"]
    f = make_fit(D, GridMatching(tuple(mt["things"]), tuple(mt["places"])))
    ck = pair / "align/decipher-split/checkpoints/one-variant-edits-1-0/iteration-08.pt"
    f.__dict__.update(torch.load(ck, map_location="cuda", weights_only=False)["state"])
else:
    f = make_fit(D, sorted(D.matchings(), key=D.count_mismatch)[0])
paths, _ = f.run(batches, seed=7)
print(f"{kind}: {len(batches)} batches, objects {objects(D)}", flush=True)
import hashlib  # noqa: E402


def run(fast):
    os.environ["GROUNDING_SMOOTH_FAST"] = "1" if fast else ""
    exact_frames(f, paths)  # warm up
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = exact_frames(f, paths)
    torch.cuda.synchronize()
    h = hashlib.sha256()
    for _b, F in out:
        h.update(F.cpu().numpy().tobytes())
    return h.hexdigest()[:16], time.perf_counter() - t


ref = run(False)
new = run(True)
print(
    f"exact_frames: plain {ref[1]:.2f}s {ref[0]}; fast {new[1]:.2f}s {new[0]} "
    f"{'identical' if ref[0] == new[0] else 'DIFFERENT'}",
    flush=True,
)
