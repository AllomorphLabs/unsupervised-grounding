"""Check (decision 32): does a change to the particle filter leave a filter pass bit for bit the
same on the GPU, and how much faster is it?

A full fit on the GPU drifts between runs (entry 115), so whole fits can't be compared. A single
filter pass from a saved state can: this loads grid pair 1's fit (agent-only edits variant, a
tuning pair) after iteration 8, runs one filter pass over the fit episodes twice, checks the two
agree, and writes a fingerprint of everything the pass returns (log-likelihood and every particle
path) with its time. Run it once with the committed code and once with the change (PYTHONPATH
pointing at a worktree of the commit, which takes precedence over the installed package), then
compare the two output files.

    uv run python scripts/diagnostics/filter_exact.py out.json
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

import grounding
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

R = Path("C:/Sites/allomorphlabs/unsupervised-grounding")
pair = R / "runs/pilot-grid-facts/pair-001"
cfg = DecipherConfig.from_yaml(R / "configs/tuning/one-variant-edits.yaml")
D = GridDecipherer(pair, cfg, "cuda")
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, "cuda")
batches = make_batches(D.lang, eps["fit"], cfg, lm, "cuda")
standardise(batches)
del lm
summary = json.loads((pair / "align/decipher-split/summary.json").read_text())
mt = summary["finalists"][1]["matching"]
f = make_fit(D, GridMatching(tuple(mt["things"]), tuple(mt["places"])))
ck = pair / "align/decipher-split/checkpoints/one-variant-edits-1-0/iteration-08.pt"


def load():
    f.__dict__.update(torch.load(ck, map_location="cuda", weights_only=False)["state"])


def digest(x, h):
    if isinstance(x, torch.Tensor):
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(x, (list, tuple)):
        for y in x:
            digest(y, h)
    elif isinstance(x, dict):
        for k in sorted(x):
            digest(x[k], h)
    elif hasattr(x, "__dict__"):  # objects such as the summary model: by their contents
        digest(vars(x), h)
    elif x is not None:
        h.update(repr(x).encode())


out = {"code": grounding.__file__}
load()
f.run(batches, seed=7)  # warm up
for k in range(2):
    load()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    paths, ll = f.run(batches, seed=7)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    f.update(paths, 8)  # one EM update from the pass's paths: checked too
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    h, u = hashlib.sha256(), hashlib.sha256()
    digest(paths, h)
    digest(f.learned(), u)
    out[f"pass {k}"] = {
        "ll": ll,
        "paths": h.hexdigest(),
        "updated state": u.hexdigest(),
        "filter seconds": t1 - t0,
        "update seconds": t2 - t1,
    }
    del paths
print(json.dumps(out, indent=1))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
