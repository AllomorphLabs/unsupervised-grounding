"""Peak GPU memory of the search's pieces at a pair's size (diagnosis; log entry 143): after
preparing (graph, batches, prior), after one fit from scratch, and with a brief refit beside it (the
search's peak: its pass's own fit and one other).

    uv run python scripts/diagnostics/fit_memory.py PAIR CONFIG "things;places" [lang= frame=]
"""

import sys
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact.run import ExactSettings, set_deterministic
from grounding.align.exact.search import fit_matching, prepare, refit, swap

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
GB = 1024**3


def report(stage):
    torch.cuda.synchronize()
    print(
        f"{stage}: allocated {torch.cuda.memory_allocated() / GB:.2f} GB, "
        f"peak {torch.cuda.max_memory_allocated() / GB:.2f}, "
        f"reserved {torch.cuda.memory_reserved() / GB:.2f}",
        flush=True,
    )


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
report("prepared")
torch.cuda.reset_peak_memory_stats()
f, dec, g = fit_matching(P, m, log=lambda s: None, **kw)
report("one fit")
torch.cuda.reset_peak_memory_stats()
refit(P, f, m, swap(m, 0, 1), (0, 1), (), log=lambda s: None, **kw)
report("fit + brief refit")
