"""Profile (decision 32): where a filter pass's time goes with every speed option on, for any
pair, without a fit checkpoint or a language model (as filter_any_exact.py builds it).

Times one pass, then the pass under the profiler (top GPU kernels; GPU busy share), then with each
main part behind a timer. ``edits`` turns on edit proposals (grid video's second variant).

    uv run python scripts/diagnostics/filter_profile_any.py PAIR CONFIG [episodes] [edits]
"""

import os
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

for e in ["GROUNDING_SAMPLER_KERNEL", "GROUNDING_SHARE_CONTEXT", "GROUNDING_DEDUPE",
          "GROUNDING_LOGNEXT_KERNEL", "GROUNDING_PREFIX"]:  # fmt: skip
    os.environ[e] = "1"

from grounding.align.decipher import (  # noqa: E402
    DecipherConfig,
    Gauss,
    GridDecipherer,
    make_batches,
    make_fit,
    sample,
)
from grounding.align.units import UnitView  # noqa: E402
from grounding.runs.record import read_record  # noqa: E402

pair, cfg_path = Path(sys.argv[1]), Path(sys.argv[2])
episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 128
edits = "edits" in sys.argv[4:]
cfg = replace(DecipherConfig.from_yaml(cfg_path), train_episodes=episodes)
if edits:
    cfg = replace(cfg, edit_proposals=True, edit_things="movers")
D = GridDecipherer(pair, cfg, "cuda")
D.fm.sampler_kernel = True
D.fm.share_context = True
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
batches = make_batches(D.lang, eps["fit"], cfg, None, "cuda")
f = make_fit(D, sorted(D.matchings(), key=D.count_mismatch)[0])


def wall(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t, r


f.run(batches, seed=7)
plain, _ = wall(lambda: f.run(batches, seed=7))
steps = sum(int(b.real.any(1).sum()) - 1 for b in batches)
print(f"{pair} frame {D.d}: one pass {plain:.2f}s, {len(batches)} batches, {steps} steps "
      f"({1000 * plain / steps:.1f} ms a step)", flush=True)  # fmt: skip
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    w, _ = wall(lambda: f.run(batches, seed=7))
ev = prof.key_averages()
gpu = sum(e.self_device_time_total for e in ev) / 1e6
print(f"profiled pass: {w:.2f}s wall, GPU kernels {gpu:.2f}s ({100 * gpu / w:.0f}%)")
for e in sorted(ev, key=lambda e: -e.self_device_time_total)[:14]:
    print(f"  {e.key[:60]:60s} {e.self_device_time_total / 1e3:8.1f} ms {e.count:6d} calls")
print("CPU side:")
for e in sorted(ev, key=lambda e: -e.self_cpu_time_total)[:16]:
    print(f"  {e.key[:60]:60s} {e.self_cpu_time_total / 1e3:8.1f} ms {e.count:6d} calls")
if "notimers" in sys.argv[4:]:
    sys.exit()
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
for name, label in [("sample_next", "frame model: sample candidates"),
                    ("context_at", "frame model: context of a new frame"),
                    ("log_prob_next", "frame model: probability of edits")]:  # fmt: skip
    if hasattr(fm, name):
        setattr(fm, name, timed(label, getattr(fm, name)))
f.emit_words = timed("emissions (words given frames)", f.emit_words)
UnitView.__call__ = timed("unit views", UnitView.__call__)
D.valid = timed("frame validity", D.valid)
if hasattr(D, "edits"):
    D.edits = timed("edit proposals", D.edits)
Gauss.logp = timed("summary model terms", Gauss.logp)
wrapped, _ = wall(lambda: f.run(batches, seed=7))
print(f"with timers: {wrapped:.2f}s")
for label, s in sorted(spent.items(), key=lambda x: -x[1]):
    print(f"  {label:40s} {s:6.2f}s {100 * s / wrapped:5.1f}%  ({calls[label]} calls)")
rest = wrapped - sum(spent.values())
print(f"  {'everything else':40s} {rest:6.2f}s {100 * rest / wrapped:5.1f}%")
