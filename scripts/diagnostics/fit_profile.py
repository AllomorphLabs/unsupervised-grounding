"""Where a fit from scratch spends its time (diagnosis; log entry 144): one fit of a matching, with
the schedule's parts wrapped in timers that wait for the GPU, so each part's own time is measured.
Parts nest (a round holds its decodes), so the times overlap; ``decode`` is split by kind.

    uv run python scripts/diagnostics/fit_profile.py PAIR CONFIG "things;places" [lang= frame=]
"""

import functools
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact import decode as dec_mod
from grounding.align.exact import estep, inverse, schedule, summary, tying
from grounding.align.exact import fit as fit_mod
from grounding.align.exact.run import ExactSettings, set_deterministic
from grounding.align.exact.search import fit_matching, prepare

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
pair, config, match = Path(args[0]), Path(args[1]), args[2]
settings = ExactSettings.from_yaml(config)
set_deterministic(settings)
cfg = replace(
    DecipherConfig.from_yaml(config),
    lang_model=opt.get("lang", "lang"),
    frame_model=opt.get("frame", "obs"),
)
th, pl = match.split(";")
m = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
kw = {k: getattr(settings, k) for k in ("kappa", "chunk", "cache", "sampler", "fused", "estep")}
T = defaultdict(float)
N = defaultdict(int)


def timed(name_of):
    def wrap(fn):
        @functools.wraps(fn)
        def inner(*a, **k):
            name = name_of(a, k)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                torch.cuda.synchronize()
                T[name] += time.perf_counter() - t0
                N[name] += 1

        return inner

    return wrap


def decode_kind(a, k):
    if k.get("counts") is not None:
        return "decode: word counts (forward-backward)"
    if a[2:3] and a[2] is not None or k.get("stats") is not None:
        return "decode: summary sums (forward-backward)"
    if k.get("ll_out") is not None or k.get("ll_eps") is not None:
        return "decode: likelihood only (forward)"
    return "decode: other"


dec_mod.Decoder.decode = timed(decode_kind)(dec_mod.Decoder.decode)
fit_mod.ExactFit.round = timed(lambda a, k: "round (all of it)")(fit_mod.ExactFit.round)
fit_mod.ExactFit.priors = timed(lambda a, k: "priors (prior + backgrounds)")(
    fit_mod.ExactFit.priors
)
inverse.InversePrior.apply = timed(lambda a, k: "  of which the language model's prior")(
    inverse.InversePrior.apply
)
schedule.kind_tie = timed(lambda a, k: "kind tying")(schedule.kind_tie)
tying.kind_tie = schedule.kind_tie
summary.SummaryFitter.mstep = timed(lambda a, k: "summary M-step (with its passes)")(
    summary.SummaryFitter.mstep
)
summary.SummaryFitter.from_words = timed(lambda a, k: "summary start (from_words)")(
    summary.SummaryFitter.from_words
)
fit_mod.apply_counts = timed(lambda a, k: "apply counts")(estep.apply_counts)

D = GridDecipherer(pair, cfg, "cuda")
cancel = pair / "align" / "exact" / "cancel.pt"
P = prepare(
    D,
    tau=settings.tau,
    cancel=torch.load(cancel, weights_only=False) if cancel.exists() else None,
    cancel_args={
        "n": settings.cancel_n,
        "n_ctx": settings.cancel_ctx,
        "ctx_sent": settings.cancel_sent,
    },
    log=lambda s: None,
)
torch.cuda.synchronize()
t0 = time.perf_counter()
fit_matching(P, m, log=lambda s: None, **kw)
torch.cuda.synchronize()
total = time.perf_counter() - t0
print(f"PROFILE fit from scratch: {total:.0f} s", flush=True)
for name in sorted(T, key=lambda n: -T[n]):
    print(f"PROFILE {name}: {T[name]:.1f} s in {N[name]} calls ({100 * T[name] / total:.0f}%)",
          flush=True)  # fmt: skip
