"""Check (decision 32): do the frame model's speed options leave a particle-filter pass bit for bit
the same as the committed code?

Loads grid pair 1's fit (agent-only edits variant, a tuning pair) after iteration 8, as
``filter_exact.py`` does, and runs one filter pass with each option off and on, from the same
seed, on the device given (``cpu`` first; ``cuda`` only when the GPU is free). Each pass is
fingerprinted (log-likelihood and every particle path) and compared with the pass with every
option off, which is the committed code's path. Exits with an error if any differs.

Options: on both devices, ``share_context`` (the sampler's context projections computed once per
context and repeated) and ``dedupe`` (per-particle work done once per distinct particle); on the
GPU only, ``sampler_kernel`` (the sampler as one kernel, skipping the rows of finished episodes),
``lognext_kernel`` (the edit proposals' frame-model pass by our own kernel) and ``prefix`` (only
the cache positions written so far copied and attended to); then every option on, twice.
``latest`` runs only the committed path and every option on, twice.

    uv run python scripts/diagnostics/filter_options_exact.py cpu [episodes] [latest]
"""

import hashlib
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
from grounding.models.train import load_model
from grounding.runs.record import read_record

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 64
latest = "latest" in sys.argv[3:]  # only every option on, against the committed path
R = Path(__file__).resolve().parents[2]
pair = R / "runs/pilot-grid-facts/pair-001"
cfg = DecipherConfig.from_yaml(R / "configs/tuning/one-variant-edits.yaml")
cfg = replace(cfg, train_episodes=episodes, batch=min(cfg.batch, episodes))
D = GridDecipherer(pair, cfg, dev)
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, dev)
batches = make_batches(D.lang, eps["fit"], cfg, lm, dev)
standardise(batches)
del lm
summary = json.loads((pair / "align/decipher-split/summary.json").read_text())
mt = summary["finalists"][1]["matching"]
f = make_fit(D, GridMatching(tuple(mt["things"]), tuple(mt["places"])))
ck = pair / "align/decipher-split/checkpoints/one-variant-edits-1-0/iteration-08.pt"
state = torch.load(ck, map_location=dev, weights_only=False)["state"]


def digest(x, h):
    if isinstance(x, torch.Tensor):
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(x, (list, tuple)):
        for y in x:
            digest(y, h)


def run(**options):
    for k in ("share_context", "sampler_kernel"):
        setattr(D.fm, k, options.get(k, False))
    # Options read from the environment by the filter itself.
    os.environ["GROUNDING_DEDUPE"] = "1" if options.get("dedupe") else ""
    os.environ["GROUNDING_LOGNEXT_KERNEL"] = "1" if options.get("lognext_kernel") else ""
    os.environ["GROUNDING_PREFIX"] = "1" if options.get("prefix") else ""
    os.environ["GROUNDING_CALL_GRAPHS"] = "1" if options.get("call_graphs") else ""
    D.fm.__dict__.pop("_graphs", None)
    f.__dict__.update(state)
    if dev == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    paths, ll = f.run(batches, seed=7)
    if dev == "cuda":
        torch.cuda.synchronize()
    h = hashlib.sha256()
    digest([[traj, mv] for _b, traj, mv in paths], h)
    return h.hexdigest()[:16], ll, time.perf_counter() - t


cases = [{}, {}, {"share_context": True}, {"dedupe": True}]
if dev == "cuda":
    cases += [{"sampler_kernel": True}, {"sampler_kernel": True, "share_context": True}]
    cases += [{"lognext_kernel": True}, {"prefix": True}]
# Every option on (GPU only), twice.
fast = {"sampler_kernel": True, "share_context": True, "dedupe": True}
fast = {**fast, "lognext_kernel": True, "prefix": True}
if dev == "cuda":
    cases += [fast, fast]
if latest:
    cases = [{}, fast, {**fast, "call_graphs": True}, fast, {**fast, "call_graphs": True}]
ref = None
bad = 0
for options in cases:
    fp, ll, s = run(**options)
    ref = ref or (fp, ll)
    same = (fp, ll) == ref
    bad += not same
    print(
        f"{options or 'committed path'}: {fp} loglik {ll:.10f} {s:.1f}s "
        f"{'identical' if same else 'DIFFERENT'}",
        flush=True,
    )
if bad:
    sys.exit(f"{bad} passes differ")
print("all identical")
