"""Refit contest (tuning pairs only; the true matching is the base, so this is diagnosis): can the
search's refits be shorter, and can swaps be screened before their joint rounds?

The search fits its best candidate and resolves each single swap that leads into the top
candidates by two refits from that fit on equal footing (the swap, and a control with the same
slots reset), judged by the held-out score with a 3-standard-error margin (decision 56). Here
the base is the true matching, so every swap is a wrong matching: each should lose, except an
exact symmetry (a near-tie). For every swap and each refit schedule (2 words-only + 2 joint
rounds, the method's; 1 + 1): the margin and verdict, the words-only score after the first stage
(for screening), and the time.

    uv run python scripts/diagnostics/refit_contest.py PAIR CONFIG "things;places" CANCEL SUPPORT
        [top=32] [device=cuda]
"""

import copy
import itertools
import sys
import time
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact.relabel import relabel
from grounding.align.exact.schedule import Stage, run
from grounding.align.exact.search import (
    fit_matching,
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
top = int(opt.get("top", 32))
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
KW = {"sampler": "v2", "fused": dev == "cuda", "cache": False, "estep": opt.get("estep", "sampled")}
WANT = opt.get("schedules", "2+2,1+1").split(",")  # (schedules=1+1) a subset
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


def say(s):
    print(s, flush=True)


t0 = time.time()
f0, dec0, g0 = fit_matching(P, truth, log=lambda s: None, **KW)
say(f"truth fitted ({time.time() - t0:.0f}s)")
ranked = sorted(D.matchings(), key=D.count_mismatch)
pool = set(ranked[:top])
n_th = len(truth.things)
n_slots = n_th + len(truth.places)
swaps = [(i, j) for i, j in itertools.combinations(range(n_slots), 2) if swap(truth, i, j) in pool]
groups = D.thing_groups()
say(f"{len(swaps)} swaps into the top {top}; thing groups {groups}")


def refit(m1, rt, rp, stages):
    """search.refit, also scoring the words-only stage's end (for screening)."""
    f, dec = new_fit(P, m1, **KW)
    f.__dict__.update(
        {k: copy.deepcopy(v) for k, v in f0.__dict__.items() if k not in ("D", "focus_mask")}
    )
    relabel(P.D, f, truth, m1, P.G.views, reset=True, reset_things=rt, reset_places=rp,
            log=lambda s: None)  # fmt: skip
    early = {}

    def after(si, it, g):
        if si == 0 and it == stages[0].em - 1:
            early["ll"] = held_out_episodes(dec, None, P.select)

    t = time.time()
    sf = SummaryFitter(P.G, P.fitb, P.pairs)
    g = run(P.D, m1, f, dec, sf, P.fitb, stages, inverse=P.inverse, log=lambda s: None,
            after_round=after)  # fmt: skip
    return held_out_episodes(dec, g, P.select), early["ll"], time.time() - t


for name, stages in SCHEDULES.items():
    if name not in WANT:
        continue
    controls = {}
    for i, j in swaps:
        rt = tuple(s for s in (i, j) if s < n_th)
        rp = tuple(s - n_th for s in (i, j) if s >= n_th)
        if (rt, rp) not in controls:
            controls[(rt, rp)] = refit(truth, rt, rp, stages)
        (ll_c, n), (ew_c, _), tc = controls[(rt, rp)]
        (ll_a, _), (ew_a, _), ta = refit(swap(truth, i, j), rt, rp, stages)
        d, se, win = margin_test(ll_a, ll_c, n)
        verdict = "keep" if win else ("undecided" if d > -3 * se else "reject")
        de, see, _ = margin_test(ew_a, ew_c, n)
        sym = len(rt) == 2 and any(set(rt) <= set(gr) for gr in groups if len(gr) == 2)
        say(f"{name} swap {i}<->{j} ({'agents' if sym else 'other'}): {d:+.4f} (SE {se:.4f}) -> "
            f"{verdict}; words-only stage {de:+.4f} (SE {see:.4f}); {tc + ta:.0f}s")  # fmt: skip
say(f"CONTEST_DONE ({time.time() - t0:.0f}s)")
