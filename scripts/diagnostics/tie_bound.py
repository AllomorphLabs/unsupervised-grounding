"""The evidence for H3 (a″)'s tie bound (diagnosis, development pairs only): each reading one swap
away from the truth, and the truth, fitted from cold by the method's full schedule; their selection
scores and each one's gap below the truth. The rule, fixed before these runs: the bound is half the
smallest gap of a reading that is not an image of the truth under the world's symmetries, and must
exceed the gaps seen between two namings of an exact symmetry.

    uv run python scripts/diagnostics/tie_bound.py PAIR CONFIG "things;places" CANCEL SUPPORT
        swaps=0-4,1-3,... [lang=NAME frame=NAME]
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact.search import fit_matching, held_out, prepare, swap

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
pair, config, match, cancel, support = args[:5]
cfg = DecipherConfig.from_yaml(Path(config))
cfg = replace(cfg, lang_model=opt.get("lang", cfg.lang_model),
              frame_model=opt.get("frame", cfg.frame_model))  # fmt: skip
th, pl = match.split(";")
truth = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
D = GridDecipherer(Path(pair), cfg, "cuda")
P = prepare(D, support_cache=None if support == "-" else Path(support),
            cancel=None if cancel == "-" else torch.load(cancel, weights_only=False),
            cancel_args={"n": 100, "n_ctx": 32, "ctx_sent": 12}, log=lambda s: None)  # fmt: skip
KW = {"sampler": "v2", "fused": True, "cache": False, "estep": "exact"}
t0 = time.time()


def score(m):
    f, dec, g = fit_matching(P, m, log=lambda s: None, **KW)
    return held_out(dec, g, P.select)


base = score(truth)
print(f"TIEBOUND truth {base:.4f} ({time.time() - t0:.0f}s)", flush=True)
for s in opt["swaps"].split(","):
    i, j = (int(x) for x in s.split("-"))
    sc = score(swap(truth, i, j))
    print(f"TIEBOUND swap {i}<->{j}: {sc:.4f}, gap below the truth {base - sc:+.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
