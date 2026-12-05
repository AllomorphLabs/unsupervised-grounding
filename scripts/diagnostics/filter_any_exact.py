"""Check (decision 32): every speed option on against the committed path, for a filter pass on
any pair, without a fit checkpoint or a language model.

Builds the decipherer for ``pair`` with ``config``, batches from the fit episodes without
summaries (so no language model is needed: the frame model's work is all exercised), a fresh fit
for the first matching (edit proposals on, for grid video), and runs a pass with every option off
and then on, twice, comparing fingerprints (log-likelihood and every particle path) and timing
them. For the main worlds' shapes before their language models exist. GPU.

    uv run python scripts/diagnostics/filter_any_exact.py PAIR CONFIG [episodes]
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

pair, cfg_path = Path(sys.argv[1]), Path(sys.argv[2])
episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 320
cfg = DecipherConfig.from_yaml(cfg_path)
cfg = replace(cfg, train_episodes=episodes)
D = GridDecipherer(pair, cfg, "cuda")
if D.units.shape is not None:  # grid video: with edit proposals, to exercise their frame model pass
    cfg = replace(cfg, edit_proposals=True, edit_things="movers")
    D = GridDecipherer(pair, cfg, "cuda")
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
batches = make_batches(D.lang, eps["fit"], cfg, None, "cuda")
f = make_fit(D, sorted(D.matchings(), key=D.count_mismatch)[0])
ENV = [
    "GROUNDING_SAMPLER_KERNEL",
    "GROUNDING_SHARE_CONTEXT",
    "GROUNDING_DEDUPE",
    "GROUNDING_LOGNEXT_KERNEL",
    "GROUNDING_PREFIX",
]


def run(on: bool):
    for e in ENV:
        os.environ[e] = "1" if on else ""
    D.fm.sampler_kernel = on
    D.fm.share_context = on
    D.fm.__dict__.pop("_graphs", None)
    torch.cuda.synchronize()
    t = time.perf_counter()
    paths, ll = f.run(batches, seed=7)
    torch.cuda.synchronize()
    h = hashlib.sha256()
    for _b, traj, mv in paths:
        h.update(traj.cpu().numpy().tobytes())
        h.update(mv.cpu().numpy().tobytes())
    return h.hexdigest()[:16], ll, time.perf_counter() - t


print(f"{pair}: frame {D.d}, {len(batches)} batches ({[b.real.shape[1] for b in batches]})")
ref = None
bad = 0
for on in (False, True, False, True):
    fp, ll, s = run(on)
    ref = ref or (fp, ll)
    same = (fp, ll) == ref
    bad += not same
    print(
        f"{'all options' if on else 'committed path'}: {fp} {ll:.10f} {s:.1f}s "
        f"{'identical' if same else 'DIFFERENT'}",
        flush=True,
    )
sys.exit(1 if bad else 0)
