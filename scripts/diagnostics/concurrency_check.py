"""Measure (decision 32): would running two or three searches side by side on the one GPU get
more done per hour?

Each worker is a separate process that loads grid pair 1's fit (a tuning pair, as
``filter_options_exact.py``) and runs a number of filter passes over 64 fit episodes, with the
speed options given. Runs 1, then 2, then 3 workers at once and reports passes per minute in
total, and each worker's peak GPU memory. Jobs side by side change no result (each is
deterministic and independent); this only asks whether the GPU has room for them.

    uv run python scripts/diagnostics/concurrency_check.py [passes] [option ...]
    (e.g. ``... 6 sampler_kernel share_context``)
"""

import json
import subprocess
import sys
import time
from pathlib import Path

WORKER = r"""
import json, sys, time
from dataclasses import replace
from pathlib import Path
import torch
from grounding.align.decipher import (DecipherConfig, GridDecipherer, GridMatching, make_batches,
                                      make_fit, sample, standardise)
from grounding.models.train import load_model
from grounding.runs.record import read_record
passes, opts = int(sys.argv[1]), sys.argv[2:]
R = Path(r"C:/Sites/allomorphlabs/unsupervised-grounding")
pair = R / "runs/pilot-grid-facts/pair-001"
cfg = DecipherConfig.from_yaml(R / "configs/tuning/one-variant-edits.yaml")
cfg = replace(cfg, train_episodes=64)
D = GridDecipherer(pair, cfg, "cuda")
for o in opts:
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
f.run(batches, seed=7)
torch.cuda.synchronize()
print("READY", flush=True)
sys.stdin.readline()  # wait for the go
t = time.perf_counter()
for p in range(passes):
    f.run(batches, seed=7 + p)
torch.cuda.synchronize()
print(json.dumps({"seconds": time.perf_counter() - t,
                  "peak_gb": torch.cuda.max_memory_allocated() / 2**30}), flush=True)
"""

passes = int(sys.argv[1]) if len(sys.argv) > 1 else 6
opts = sys.argv[2:]
here = Path(__file__).resolve().parents[2]
for k in (1, 2, 3):
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", WORKER, str(passes), *opts],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            cwd=here,
        )
        for _ in range(k)
    ]
    for p in procs:  # all loaded before any starts, so only the passes overlap
        while p.stdout.readline().strip() != "READY":
            pass
    t = time.perf_counter()
    for p in procs:
        p.stdin.write("go\n")
        p.stdin.flush()
    res = [json.loads(p.stdout.readline()) for p in procs]
    wall = time.perf_counter() - t
    for p in procs:
        p.wait()
    rate = k * passes / wall * 60
    peaks = ", ".join(f"{r['peak_gb']:.1f}" for r in res)
    print(
        f"{k} worker(s): {wall:.1f}s for {k * passes} passes, {rate:.1f} passes a minute "
        f"(peak GB per worker: {peaks})",
        flush=True,
    )
