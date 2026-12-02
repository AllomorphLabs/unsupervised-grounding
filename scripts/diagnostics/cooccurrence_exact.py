"""Check (decision 32): do the speed options leave the co-occurrence control's filter pass bit for
bit the same, and how much faster is it?

Builds the control (``configs/grid-frozen-v2-cooccurrence.yaml``: counted transitions, no language
model) on grid pair 1 of pilot-grid-facts (a tuning pair), for the frozen search's first matching,
and runs full-size filter passes (256 fit episodes) from the same seed with each option off and on.
Each pass is fingerprinted (log-likelihood and every particle path) and compared with the pass
with every option off. Exits with an error if any differs. GPU; a few minutes.

    uv run python scripts/diagnostics/cooccurrence_exact.py [option ...]
    (options: call_graphs, dedupe; default: each alone, then all together)
"""

import hashlib
import os
import sys
import time
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, make_batches, make_fit, sample
from grounding.runs.record import read_record

R = Path(__file__).resolve().parents[2]
pair = R / "runs/pilot-grid-facts/pair-001"
cfg = DecipherConfig.from_yaml(R / "configs/grid-frozen-v2-cooccurrence.yaml")
D = GridDecipherer(pair, cfg, "cuda")
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
batches = make_batches(D.lang, eps["fit"], cfg, None, "cuda")
f = make_fit(D, sorted(D.matchings(), key=D.count_mismatch)[0])
ENV = {"call_graphs": "GROUNDING_CALL_GRAPHS", "dedupe": "GROUNDING_DEDUPE"}


def digest(x, h):
    if isinstance(x, torch.Tensor):
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(x, (list, tuple)):
        for y in x:
            digest(y, h)


def run(options):
    for k, e in ENV.items():
        os.environ[e] = "1" if k in options else ""
    torch.cuda.synchronize()
    t = time.perf_counter()
    paths, ll = f.run(batches, seed=7)
    torch.cuda.synchronize()
    h = hashlib.sha256()
    digest([[traj, mv] for _b, traj, mv in paths], h)
    return h.hexdigest()[:16], ll, time.perf_counter() - t


chosen = [a for a in sys.argv[1:] if a in ENV]
cases = [[], []] + ([[a] for a in ENV] + [list(ENV)] if not chosen else [chosen, chosen])
ref, bad = None, 0
for options in cases:
    fp, ll, s = run(options)
    ref = ref or (fp, ll)
    same = (fp, ll) == ref
    bad += not same
    print(
        f"{options or 'committed path'}: {fp} loglik {ll:.10f} {s:.2f}s "
        f"{'identical' if same else 'DIFFERENT'}",
        flush=True,
    )
if bad:
    sys.exit(f"{bad} passes differ")
print("all identical")
