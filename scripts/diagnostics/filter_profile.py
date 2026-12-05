"""Profile (decision 32): where does one particle-filter pass spend its time?

Loads grid pair 1's fit (agent-only edits variant, a tuning pair) after iteration 8, as
scripts/diagnostics/filter_exact.py does, times one plain filter pass over the fit episodes, then
times one more pass with each main part wrapped in a timer that waits for the GPU before and
after it. The waits change the overlap between parts, so the shares are approximate; the plain
pass's time is the real one.

    uv run python scripts/diagnostics/filter_profile.py [option ...]
    (options set on the frame model, e.g. ``sampler_kernel share_context``; with options the fit
    episodes are cut to 64, as the speed checks use, and the GPU kernels taking most time are
    listed too)
"""

import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align.decipher import (
    DecipherConfig,
    Gauss,
    GridDecipherer,
    GridMatching,
    make_batches,
    make_fit,
    sample,
    standardise,
)
from grounding.align.units import UnitView
from grounding.models.train import load_model
from grounding.runs.record import read_record

R = Path(__file__).resolve().parents[2]
pair = R / "runs/pilot-grid-facts/pair-001"
cfg = DecipherConfig.from_yaml(R / "configs/tuning/one-variant-edits.yaml")
opts = sys.argv[1:]
if opts:
    cfg = replace(cfg, train_episodes=64)
D = GridDecipherer(pair, cfg, "cuda")
for o in opts:
    if o in ("dedupe", "lognext_kernel", "prefix"):  # read by the filter from the environment
        os.environ["GROUNDING_" + o.upper()] = "1"
    elif o.startswith("sampler_kernel="):
        D.fm.sampler_kernel = int(o.split("=")[1])
    else:
        setattr(D.fm, o, True)
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, "cuda")
batches = make_batches(D.lang, eps["fit"], cfg, lm, "cuda")
standardise(batches)
del lm
summary = json.loads((pair / "align/decipher-split/summary.json").read_text())
mt = summary["finalists"][1]["matching"]
f = make_fit(D, GridMatching(tuple(mt["things"]), tuple(mt["places"])))
ck = pair / "align/decipher-split/checkpoints/one-variant-edits-1-0/iteration-08.pt"
f.__dict__.update(torch.load(ck, map_location="cuda", weights_only=False)["state"])

f.run(batches, seed=7)  # warm up (and record the sampler's CUDA graph)
torch.cuda.synchronize()
t0 = time.perf_counter()
f.run(batches, seed=7)
torch.cuda.synchronize()
plain = time.perf_counter() - t0
steps = sum(int(b.real.any(1).sum()) - 1 for b in batches)
print(f"one filter pass: {plain:.1f}s over {steps} steps ({1000 * plain / steps:.1f} ms a step)")

spent = defaultdict(float)
calls = defaultdict(int)


def timed(name, fn):
    def wrapper(*a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        spent[name] += time.perf_counter() - t
        calls[name] += 1
        return out

    return wrapper


fm = D.fm
fm.sample_next = timed("frame model: sample candidates", fm.sample_next)
fm.context_at = timed("frame model: context of a new frame", fm.context_at)
fm.log_prob_next = timed("frame model: probability of edits", fm.log_prob_next)
f.emit_words = timed("emissions (words given frames)", f.emit_words)
f.start_emit = timed("emissions at the start", f.start_emit)
UnitView.__call__ = timed("unit views", UnitView.__call__)  # the class: D.view is an object
D.valid = timed("frame validity", D.valid)
D.edits = timed("edit proposals", D.edits)
Gauss.logp = timed("summary model terms", Gauss.logp)
torch.cuda.synchronize()
t0 = time.perf_counter()
f.run(batches, seed=7)
torch.cuda.synchronize()
wrapped = time.perf_counter() - t0
print(f"with timers: {wrapped:.1f}s")
for name, s in sorted(spent.items(), key=lambda x: -x[1]):
    print(f"  {name:40s} {s:6.1f}s {100 * s / wrapped:5.1f}%  ({calls[name]} calls)")
rest = wrapped - sum(spent.values())
print(f"  {'everything else (resampling, weights)':40s} {rest:6.1f}s {100 * rest / wrapped:5.1f}%")

from torch.profiler import ProfilerActivity, profile  # noqa: E402

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    f.run(batches, seed=7)
    torch.cuda.synchronize()
    w = time.perf_counter() - t0
ev = prof.key_averages()
busy = sum(e.self_device_time_total for e in ev) / 1e6
print(f"profiled pass: {w:.1f}s wall, GPU kernels {busy:.1f}s ({100 * busy / w:.0f}%)")
print(ev.table(sort_by="self_device_time_total", row_limit=25))
