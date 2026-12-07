"""Does a fit from scratch reproduce across processes, and does what ran before it in the process
change it? (diagnosis, development pairs only; experiment log entry 135: two scripts fitting one
swapped reading of the spent rehearsal pair from scratch gave 18.7207 and 18.7422.)

Fits matching ``truth`` with slots ``i`` and ``j`` exchanged, by the search's own code and the
frozen settings, in one of three ways, and prints its selection score and a hash of its per-episode
scores:

- ``mode=alone``: that fit only;
- ``mode=after_truth``: the truth fitted first (as ``tie_bound.py`` does);
- ``mode=after_refits``: the truth fitted, then the swap's two brief refits (as
  ``two_way_contest.py`` does), then the fit.

``det=1`` switches on PyTorch's deterministic algorithms for the whole process (warnings only, so an
operation with no deterministic version is reported, not refused); ``fill=0`` with it skips their
NaN fill of new memory.

    uv run python scripts/diagnostics/repro_fit.py PAIR CONFIG "things;places" CANCEL i-j
        mode=alone [det=1] [lang=NAME frame=NAME]
"""

import hashlib
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import torch

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
if opt.get("det") == "1":
    torch.use_deterministic_algorithms(True, warn_only=True)
    warnings.simplefilter("always")
    if opt.get("fill") == "0":  # no NaN fill of new memory (a guard only; training runs without it)
        torch.utils.deterministic.fill_uninitialized_memory = False

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching  # noqa: E402
from grounding.align.exact.search import (  # noqa: E402
    fit_matching,
    held_out_episodes,
    prepare,
    refit,
    swap,
)

pair, config, match, cancel, sw = args[:5]
cfg = DecipherConfig.from_yaml(Path(config))
cfg = replace(cfg, lang_model=opt.get("lang", cfg.lang_model),
              frame_model=opt.get("frame", cfg.frame_model))  # fmt: skip
th, pl = match.split(";")
truth = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
i, j = (int(x) for x in sw.split("-"))
D = GridDecipherer(Path(pair), cfg, "cuda")
seen = []
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    P = prepare(D, cancel=torch.load(cancel, weights_only=False), log=lambda s: None)
    KW = {"sampler": "v2", "fused": True, "cache": False, "estep": "exact"}
    t0 = time.time()
    mode = opt.get("mode", "alone")
    if mode in ("after_truth", "after_refits"):
        fT = fit_matching(P, truth, log=lambda s: None, **KW)
        if mode == "after_refits":
            n_th = len(truth.things)
            rt = tuple(s for s in (i, j) if s < n_th)
            rp = tuple(s - n_th for s in (i, j) if s >= n_th)
            refit(P, fT[0], truth, truth, rt, rp, log=lambda s: None, **KW)
            refit(P, fT[0], truth, swap(truth, i, j), rt, rp, log=lambda s: None, **KW)
    f, dec, g = fit_matching(P, swap(truth, i, j), log=lambda s: None, **KW)
    ll, n = held_out_episodes(dec, g, P.select)
    seen = sorted({str(w.message).split("\n")[0][:160] for w in caught})
h = hashlib.sha256(ll.tobytes()).hexdigest()[:16]
graph = hashlib.sha256(P.G.Tval.cpu().numpy().tobytes()).hexdigest()[:16]
print(f"REPRO mode={mode} det={opt.get('det', '0')}: {ll.sum() / n.sum():.6f} "
      f"episodes-hash {h} graph-hash {graph} ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
for s in seen:
    print(f"REPRO warning: {s}", flush=True)
