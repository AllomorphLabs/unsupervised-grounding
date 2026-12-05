"""Profile (decision 32): where does the co-occurrence control's filter spend its time?

The control (``configs/grid-frozen-v2-cooccurrence.yaml``) replaces the world model with counted
transitions (``CountedFrames``) and has no language model. Builds it on grid pair 1 of
pilot-grid-facts (a tuning pair) for the frozen search's first matching, times one filter pass over
64 fit episodes, then the same pass with its main parts timed (the timers wait for the GPU, so
shares are approximate), and how often a frame has to be looked up by nearest neighbour.

    uv run python scripts/diagnostics/cooccurrence_profile.py
"""

import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, make_batches, make_fit, sample
from grounding.align.units import UnitView
from grounding.runs.record import read_record

R = Path(__file__).resolve().parents[2]
pair = R / "runs/pilot-grid-facts/pair-001"
cfg = DecipherConfig.from_yaml(R / "configs/grid-frozen-v2-cooccurrence.yaml")
cfg = replace(cfg, train_episodes=64)
D = GridDecipherer(pair, cfg, "cuda")
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
batches = make_batches(D.lang, eps["fit"], cfg, None, "cuda")
m = sorted(D.matchings(), key=D.count_mismatch)[0]
f = make_fit(D, m)
f.run(batches, seed=7)  # warm up
torch.cuda.synchronize()
t0 = time.perf_counter()
f.run(batches, seed=7)
torch.cuda.synchronize()
plain = time.perf_counter() - t0
print(f"one filter pass: {plain:.1f}s")

spent, calls = defaultdict(float), defaultdict(int)
misses = {"looked up": 0, "nearest": 0}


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
orig_source = fm._source


def source(h):
    code = (h.long() * fm.bits).sum(1)
    idx = torch.searchsorted(fm.codes, code).clamp(max=len(fm.codes) - 1)
    misses["looked up"] += len(h)
    misses["nearest"] += int((fm.codes[idx] != code).sum())
    return orig_source(h)


fm._source = timed("counted frames: find each frame's source", source)
fm.sample_next = timed("counted frames: sample candidates", fm.sample_next)
fm.log_prob_next = timed("counted frames: probability of edits", fm.log_prob_next)
f.emit_words = timed("emissions (words given frames)", f.emit_words)
UnitView.__call__ = timed("unit views", UnitView.__call__)
D.valid = timed("frame validity", D.valid)
if hasattr(D, "edits"):
    D.edits = timed("edit proposals", D.edits)
torch.cuda.synchronize()
t0 = time.perf_counter()
f.run(batches, seed=7)
torch.cuda.synchronize()
wrapped = time.perf_counter() - t0
print(f"with timers: {wrapped:.1f}s")
for name, s in sorted(spent.items(), key=lambda x: -x[1]):
    print(f"  {name:45s} {s:6.1f}s {100 * s / wrapped:5.1f}%  ({calls[name]} calls)")
print(f"frames needing a nearest-neighbour search: {misses['nearest']} of {misses['looked up']}")
