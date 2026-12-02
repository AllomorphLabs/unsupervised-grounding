"""Profile (decision 32): where does a finished grid search's fit spend its time, at the size of
the world it ran on?

Loads a pair's finished search (its first finalist's matching, and the state that finalist's first
variant saved for forking, after its last plain iteration), then times, from that state:

- one plain particle-filter pass over the fit episodes, and the same pass with each main part
  wrapped in a timer (the timers wait for the GPU, so shares are approximate);
- one pass under the PyTorch profiler: the kernels taking most GPU time, the operations taking
  most CPU time (forced waits show up as cudaStreamSynchronize or the operation that waited), and
  how much of the wall time the GPU was busy;
- one EM update of the pass's paths, with ``deterministic`` on (as frozen) and off, to price the
  exact word counts.

Uses no hidden truth: the matching is the search's own. Meant for the rehearsal pair, whose
purpose is to measure the frozen method's cost at the main worlds' size.

    uv run python scripts/diagnostics/search_profile.py runs/rehearsal-grid-facts/pair-000 frozen-v2
"""

import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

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

pair, name = Path(sys.argv[1]), sys.argv[2]
out = pair / "align" / name
fork = out / "fork-0-0-0.pt"
saved = torch.load(fork, map_location="cuda", weights_only=False)
cfg = DecipherConfig(**saved["config"])
D = GridDecipherer(pair, cfg, "cuda")
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, "cuda")
batches = make_batches(D.lang, eps["fit"], cfg, lm, "cuda")
standardise(batches)
del lm
mt = json.loads((out / "summary.json").read_text())["finalists"][0]["matching"]
f = make_fit(D, GridMatching(tuple(mt["things"]), tuple(mt["places"])))
f.__dict__.update(saved["state"])
it = saved["iteration"]
print(f"state after iteration {it}; {len(batches)} fit batches", flush=True)


def wall(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t, r


f.run(batches, seed=7)  # warm up (and record the sampler's CUDA graph)
plain, (paths, _) = wall(lambda: f.run(batches, seed=7))
steps = sum(int(b.real.any(1).sum()) - 1 for b in batches)
print(f"one filter pass: {plain:.1f}s over {steps} steps ({1000 * plain / steps:.1f} ms a step)")

# -- EM update, deterministic on and off --------------------------------------------------------
state = {k: v for k, v in f.learned().items()}
for det in (True, False, True, False):
    D.cfg = replace(cfg, deterministic=det)
    f.__dict__.update({k: v for k, v in state.items()})
    s, _ = wall(lambda: f.update(paths, it))
    print(f"EM update, deterministic={det}: {s:.2f}s", flush=True)
D.cfg = cfg
f.__dict__.update(state)

# -- the profiler --------------------------------------------------------------------------------
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    w, _ = wall(lambda: f.run(batches, seed=7))
events = prof.key_averages()
gpu = sum(e.self_device_time_total for e in events) / 1e6
print(f"profiled pass: {w:.1f}s wall, GPU busy {gpu:.1f}s ({100 * gpu / w:.0f}%)")
print(events.table(sort_by="self_device_time_total", row_limit=15))
print(events.table(sort_by="self_cpu_time_total", row_limit=15))

# -- per-part timers -----------------------------------------------------------------------------
spent, calls = defaultdict(float), defaultdict(int)


def timed(label, fn):
    def wrapper(*a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn(*a, **k)
        torch.cuda.synchronize()
        spent[label] += time.perf_counter() - t
        calls[label] += 1
        return r

    return wrapper


fm = D.fm
fm.sample_next = timed("frame model: sample candidates", fm.sample_next)
fm.context_at = timed("frame model: context of a new frame", fm.context_at)
fm.log_prob_next = timed("frame model: probability of edits", fm.log_prob_next)
f.emit_words = timed("emissions (words given frames)", f.emit_words)
f.start_emit = timed("emissions at the start", f.start_emit)
UnitView.__call__ = timed("unit views", UnitView.__call__)
D.valid = timed("frame validity", D.valid)
if hasattr(D, "edits"):
    D.edits = timed("edit proposals", D.edits)
Gauss.logp = timed("summary model terms", Gauss.logp)
wrapped, _ = wall(lambda: f.run(batches, seed=7))
print(f"with timers: {wrapped:.1f}s")
for label, s in sorted(spent.items(), key=lambda x: -x[1]):
    print(f"  {label:40s} {s:6.1f}s {100 * s / wrapped:5.1f}%  ({calls[label]} calls)")
rest = wrapped - sum(spent.values())
print(f"  {'everything else (resampling, weights)':40s} {rest:6.1f}s {100 * rest / wrapped:5.1f}%")
