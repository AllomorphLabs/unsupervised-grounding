"""Where one forward-backward pass spends its GPU time (diagnosis; log entry 144): a word-count pass
and a summary pass over one batch of a pair's fitting episodes, after a short fit, under
``torch.profiler``; prints each pass's kernels and operations by GPU time.

    uv run python scripts/diagnostics/pass_profile.py PAIR CONFIG "things;places" [lang= frame=]
"""

import sys
from dataclasses import replace
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact.estep import _empty
from grounding.align.exact.run import ExactSettings, set_deterministic
from grounding.align.exact.schedule import Stage
from grounding.align.exact.search import fit_matching, prepare
from grounding.align.exact.summary import SummaryFitter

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
# a short fit with a summary model, so both kinds of pass run as in a real joint round
stages = (
    Stage(em=1, summary=False),
    Stage(em=1, summary=True, kind=True, inverse=True, event=True),
)
f, dec, g = fit_matching(P, m, stages=stages, log=lambda s: None, **kw)
bt = P.fitb[0]
Phi = SummaryFitter(P.G, P.fitb, P.pairs).Phi
dz = bt.z.shape[-1]
dec.set_summary(None)
dec.decode(bt, None, preds=False, counts=_empty(f.D))  # warm-up (compilation, caches)
torch.cuda.synchronize()
for name in ("word counts", "summary sums"):
    if name == "word counts":
        dec.set_summary(None)
    else:
        dec.set_summary(g, Phi)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        if name == "word counts":
            dec.decode(bt, None, preds=False, counts=_empty(f.D))
        else:
            st = (torch.zeros(dec.K, device="cuda"), torch.zeros(dec.K, dz, device="cuda"))
            dec.decode(bt, st, preds=False)
        torch.cuda.synchronize()
    print(f"PASSPROF ==== {name} (one batch of {bt.real.shape[1]} episodes)", flush=True)
    for line in prof.key_averages().table(sort_by="cuda_time_total", row_limit=18).splitlines():
        print("PASSPROF " + line, flush=True)
