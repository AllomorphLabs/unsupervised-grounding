"""How much a fit varies with its random draws, and whether more sampled histories per update calm
it (tuning pairs only; the true matching is fitted, but the truth is not used to score). The
word tables are re-estimated each round from ``update_paths`` sampled histories per episode
(Monte Carlo EM), so the sampling noise carries from round to round. For each number of
histories, the true matching is fitted under several sampler seeds; reported: the held-out score
of each fit, and how often two fits decode the same state for the same sentence (agreement
between seeds, no truth needed), with the time.

    uv run python scripts/diagnostics/fit_spread.py PAIR CONFIG "things;places" CANCEL SUPPORT
        [seeds=4] [paths=8,32] [device=cuda]
"""

import dataclasses
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact.schedule import DEFAULT, run
from grounding.align.exact.search import held_out, new_fit, prepare
from grounding.align.exact.summary import SummaryFitter

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
pair, config, match, cancel, support = args[:5]
dev = opt.get("device", "cuda")
n_seeds = int(opt.get("seeds", 4))
paths = [int(x) for x in opt.get("paths", "8,32").split(",")]
# (esteps=sampled:3,exact:2) E-steps and seeds each, at the first number of paths
esteps = [(e.split(":")[0], int(e.split(":")[1])) for e in opt.get("esteps", "").split(",") if e]
th, pl = match.split(";")
truth = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
cfg0 = DecipherConfig.from_yaml(Path(config))
KW = {"sampler": "v2", "fused": dev == "cuda", "cache": False}


def say(s):
    print(s, flush=True)


P = None
runs = (
    [("sampled", n_p, n_seeds) for n_p in paths]
    if not esteps
    else [(e, paths[0], k) for e, k in esteps]
)
for est, n_p, n_seeds in runs:
    cfg = dataclasses.replace(cfg0, update_paths=n_p, particles=max(cfg0.particles, n_p))
    D = GridDecipherer(Path(pair), cfg, dev)
    if P is None:
        P = prepare(
            D,
            support_cache=None if support == "-" else Path(support),
            cancel=None if cancel == "-" else torch.load(cancel, weights_only=False),
            cancel_args={"n": 12, "n_ctx": 6, "ctx_sent": 3, "batch": 64}
            if cancel == "-"
            else None,
            log=lambda s: None,
        )
    else:
        P.D = D
    preds, scores, times = [], [], []
    for seed in range(n_seeds):
        t = time.time()
        f, dec = new_fit(P, truth, estep=est, **KW)
        g = run(D, truth, f, dec, SummaryFitter(P.G, P.fitb, P.pairs), P.fitb, DEFAULT,
                inverse=P.inverse, log=lambda s: None, sample_seed=seed)  # fmt: skip
        times.append(time.time() - t)
        scores.append(held_out(dec, g, P.select))
        dec.set_summary(g, None)
        pk = []
        for bt in P.score:
            for e in dec.decode(bt):
                pk.extend(e)
        preds.append(np.array(pk))
        say(f"{est} paths {n_p} seed {seed}: held-out {scores[-1]:.4f}; {times[-1]:.0f}s")
    agree = [
        float((preds[a] == preds[b]).mean()) for a, b in itertools.combinations(range(n_seeds), 2)
    ] or [1.0]
    sd = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    say(f"SPREAD {est} paths {n_p}: held-out {np.mean(scores):.4f} (sd {sd:.4f}); "
        f"seed-to-seed state agreement mean {np.mean(agree):.3f} (min {min(agree):.3f}); "
        f"fit {np.mean(times):.0f}s")  # fmt: skip
say("SPREAD_DONE")
