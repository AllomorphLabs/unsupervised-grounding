"""Refit variance (tuning pairs only; the true matching is the base: diagnosis). The search's
margin test (decision 56) bootstraps held-out episodes, so its standard error covers which
episodes were scored, not how much the fits themselves vary with their random draws. Here the
whole chain (the base fit, then each swap's control and candidate refits) is repeated with other
random draws (sample_seed), for the swaps between things, under both refit schedules: the spread
of a swap's margin across seeds is the variance the test leaves out.

    uv run python scripts/diagnostics/refit_variance.py PAIR CONFIG "things;places" CANCEL SUPPORT
        [seeds=4] [top=32] [device=cuda]
"""

import copy
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact.relabel import relabel
from grounding.align.exact.schedule import DEFAULT, Stage, run
from grounding.align.exact.search import (
    held_out_episodes,
    margin_test,
    new_fit,
    prepare,
    swap,
)
from grounding.align.exact.summary import SummaryFitter

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
pair, config, match, cancel, support = args[:5]
dev = opt.get("device", "cuda")
top, n_seeds = int(opt.get("top", 32)), int(opt.get("seeds", 4))
th, pl = match.split(";")
truth = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
D = GridDecipherer(Path(pair), DecipherConfig.from_yaml(Path(config)), dev)
P = prepare(
    D,
    support_cache=None if support == "-" else Path(support),
    cancel=None if cancel == "-" else torch.load(cancel, weights_only=False),
    cancel_args={"n": 12, "n_ctx": 6, "ctx_sent": 3, "batch": 64} if cancel == "-" else None,
    log=lambda s: None,
)
KW = {"sampler": "v2", "fused": dev == "cuda", "cache": False}
SCHEDULES = {
    "2+2": (
        Stage(em=2, summary=False, kind=True),
        Stage(em=2, summary=True, kind=True, inverse=True, event=True),
    ),
    "1+1": (
        Stage(em=1, summary=False, kind=True),
        Stage(em=1, summary=True, kind=True, inverse=True, event=True),
    ),
}
WANT = opt.get("schedules", "2+2,1+1").split(",")  # (schedules=1+1) a subset
n_th = len(truth.things)
ranked = sorted(D.matchings(), key=D.count_mismatch)
pool = set(ranked[:top])
swaps = [
    (i, j)
    for i, j in itertools.combinations(range(n_th), 2)  # swaps between things only
    if swap(truth, i, j) in pool
]
groups = D.thing_groups()


def say(s):
    print(s, flush=True)


say(f"{len(swaps)} swaps between things: {swaps}; thing groups {groups}; {n_seeds} seeds")
res = {}  # (schedule, swap) -> list of (d, se)
t0 = time.time()
for seed in range(n_seeds):
    f0, dec0 = new_fit(P, truth, **KW)
    run(P.D, truth, f0, dec0, SummaryFitter(P.G, P.fitb, P.pairs), P.fitb, DEFAULT,
        inverse=P.inverse, log=lambda s: None, sample_seed=seed)  # fmt: skip

    def refit(m1, rt, stages, seed=seed, f0=f0):
        f, dec = new_fit(P, m1, **KW)
        f.__dict__.update(
            {k: copy.deepcopy(v) for k, v in f0.__dict__.items() if k not in ("D", "focus_mask")}
        )
        relabel(P.D, f, truth, m1, P.G.views, reset=True, reset_things=rt, log=lambda s: None)
        g = run(P.D, m1, f, dec, SummaryFitter(P.G, P.fitb, P.pairs), P.fitb, stages,
                inverse=P.inverse, log=lambda s: None, sample_seed=seed)  # fmt: skip
        return held_out_episodes(dec, g, P.select)

    for name, stages in SCHEDULES.items():
        if name not in WANT:
            continue
        controls = {}
        for i, j in swaps:
            rt = (i, j)
            if rt not in controls:
                controls[rt] = refit(truth, rt, stages)
            ll_c, n = controls[rt]
            ll_a, _ = refit(swap(truth, i, j), rt, stages)
            d, se, _ = margin_test(ll_a, ll_c, n)
            res.setdefault((name, (i, j)), []).append((d, se))
            say(f"seed {seed} {name} swap {i}<->{j}: {d:+.4f} (SE {se:.4f})")
    say(f"seed {seed} done ({time.time() - t0:.0f}s)")
for (name, sw), v in sorted(res.items()):
    d = np.array([x[0] for x in v])
    se = np.array([x[1] for x in v])
    sym = any(set(sw) <= set(gr) for gr in groups if len(gr) == 2)
    total = float(np.sqrt(se.mean() ** 2 + d.var(ddof=1)))
    say(f"SUMMARY {name} swap {sw[0]}<->{sw[1]} ({'agents' if sym else 'objects'}): margin mean "
        f"{d.mean():+.4f}, sd across seeds {d.std(ddof=1):.4f}; bootstrap SE {se.mean():.4f}; "
        f"refit sd / bootstrap SE {d.std(ddof=1) / se.mean():.2f}; total SE {total:.4f}; "
        f"margins {' '.join(f'{x:+.3f}' for x in d)}")  # fmt: skip
say(f"VARIANCE_DONE ({time.time() - t0:.0f}s)")
