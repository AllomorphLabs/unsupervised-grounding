"""Two-way contest (tuning pairs only; diagnosis): does the search's swap test follow the data, or
does the refit procedure itself lean one way?

For a swap between labellings A (the true matching) and B (A with two slots exchanged), with exact
EM (deterministic):
- forward: fit under A, then the 1+1 refits of the swap and its control: d_f = score(B) - score(A);
- reverse: fit under B, then the same with A as the candidate: d_r = score(A) - score(B).

If the data prefer one labelling, the two margins have opposite signs. The data's preference for B
is (d_f - d_r) / 2, in which any lean of the procedure towards the candidate (or the control)
cancels exactly; the procedure's own lean is (d_f + d_r) / 2, about zero if the test is fair. A lean
that is not zero would push every pair's exact symmetries the same way and bias H3's swap-rate test.

    uv run python scripts/diagnostics/two_way_contest.py PAIR CONFIG "things;places" CANCEL SUPPORT
        [swaps=0-4,2-3] [device=cuda] [lang=NAME frame=NAME] [tiny=1]
"""

import copy
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact.relabel import relabel
from grounding.align.exact.schedule import DEFAULT, Stage, run
from grounding.align.exact.search import held_out_episodes, margin_test, new_fit, prepare, swap
from grounding.align.exact.summary import SummaryFitter

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
pair, config, match, cancel, support = args[:5]
dev = opt.get("device", "cuda")
SW = [tuple(int(x) for x in s.split("-")) for s in opt.get("swaps", "0-4,2-3").split(",")]
th, pl = match.split(";")
truth = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
cfg = DecipherConfig.from_yaml(Path(config))
if "lang" in opt or "frame" in opt:  # (the method config: each pair names its own models)
    cfg = replace(cfg, lang_model=opt.get("lang", cfg.lang_model),
                  frame_model=opt.get("frame", cfg.frame_model))  # fmt: skip
D = GridDecipherer(Path(pair), cfg, dev)
P = prepare(
    D,
    support_cache=None if support == "-" else Path(support),
    cancel=None if cancel == "-" else torch.load(cancel, weights_only=False),
    # no saved matrix: the method's own (the runner's sizes), or a tiny one for smoke tests
    cancel_args=(
        (
            {"n": 12, "n_ctx": 6, "ctx_sent": 3, "batch": 64}
            if opt.get("tiny") == "1"
            else {"n": 100, "n_ctx": 32, "ctx_sent": 12}
        )
        if cancel == "-"
        else None
    ),  # fmt: skip
    log=lambda s: None,
)
KW = {"sampler": "v2", "fused": dev == "cuda", "cache": False, "estep": "exact"}
# (kind1=0) the refit's words-only round untied, kind tying decided at its joint stage only (as a
# cold fit does, decision 51), not on the reset slots' fresh, uninformed tables
R11 = (
    Stage(em=1, summary=False, kind=opt.get("kind1", "1") == "1"),
    Stage(em=1, summary=True, kind=True, inverse=True, event=True),
)
n_th = len(truth.things)


def say(s):
    print(s, flush=True)


def fit(m):
    f, dec = new_fit(P, m, **KW)
    run(P.D, m, f, dec, SummaryFitter(P.G, P.fitb, P.pairs), P.fitb, DEFAULT,
        inverse=P.inverse, log=lambda s: None)  # fmt: skip
    return f


def refit(base, m0, m1, rt, rp):
    f, dec = new_fit(P, m1, **KW)
    f.__dict__.update(
        {k: copy.deepcopy(v) for k, v in base.__dict__.items() if k not in ("D", "focus_mask")}
    )
    relabel(P.D, f, m0, m1, P.G.views, reset=True, reset_things=rt, reset_places=rp,
            log=lambda s: None)  # fmt: skip
    g = run(P.D, m1, f, dec, SummaryFitter(P.G, P.fitb, P.pairs), P.fitb, R11,
            inverse=P.inverse, log=lambda s: None)  # fmt: skip
    return held_out_episodes(dec, g, P.select)


def contest(base, mA, i, j):
    """Margin of swapping (i, j) from a fit of mA: score(swap) - score(mA), and its SE."""
    rt = tuple(s for s in (i, j) if s < n_th)
    rp = tuple(s - n_th for s in (i, j) if s >= n_th)
    ll_c, n = refit(base, mA, mA, rt, rp)
    ll_a, _ = refit(base, mA, swap(mA, i, j), rt, rp)
    d, se, _ = margin_test(ll_a, ll_c, n)
    side = "truth" if mA == truth else "swapped"
    say(f"TWOWAY detail swap {i}<->{j} from {side}: control refit {ll_c.sum() / n.sum():.4f}, "
        f"candidate refit {ll_a.sum() / n.sum():.4f}")  # fmt: skip
    return d, se


def base_score(f, m):
    """A cold fit's own held-out score (no refit)."""
    from grounding.align.exact.search import held_out_episodes as hoe

    fx, dec = new_fit(P, m, **KW)
    fx.__dict__.update({k: v for k, v in f.__dict__.items() if k not in ("D", "focus_mask")})
    ll, n = hoe(dec, f.gauss, P.select)
    return ll.sum() / n.sum()


t0 = time.time()
fA = fit(truth)
say(f"fit under the truth ({time.time() - t0:.0f}s)")
for i, j in SW:
    mB = swap(truth, i, j)
    d_f, se_f = contest(fA, truth, i, j)
    fB = fit(mB)
    sa, sb = base_score(fA, truth), base_score(fB, mB)
    say(f"TWOWAY detail base fits: truth {sa:.4f}, swapped {sb:.4f}")
    d_r, se_r = contest(fB, mB, i, j)
    pref = (d_f - d_r) / 2
    lean = (d_f + d_r) / 2
    se = 0.5 * (se_f**2 + se_r**2) ** 0.5
    say(f"TWOWAY swap {i}<->{j}: forward {d_f:+.4f} (SE {se_f:.4f}), reverse {d_r:+.4f} "
        f"(SE {se_r:.4f}); the data prefer the swapped labelling by {pref:+.4f}, the procedure "
        f"leans to the candidate by {lean:+.4f} (SE {se:.4f}, {lean / se:+.1f} SE); "
        f"{time.time() - t0:.0f}s")  # fmt: skip
say(f"TWOWAY_DONE ({time.time() - t0:.0f}s)")
