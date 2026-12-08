"""The interventional prior's variants (diagnosis, development pairs only; log entries 137-138):
the true matching fitted from scratch by the method's own code, with a given language model's own
summaries and prior, under a variant of how the prior is used (``inverse_tau``,
``inverse_graph``). One fit per process: holding several fits at the main worlds' size spills out
of GPU memory (entry 137).

    uv run python scripts/diagnostics/prior_variant.py PAIR CONFIG "things;places" CANCEL NAME
        [lang=NAME frame=NAME tau=0.05 graph=0]

CANCEL: a saved prior (cancellation matrix) of that language model, or "-" to build it.
Writes ``align/NAME`` (decoded score episodes and summary) for ``score_by_image.py``.
"""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact.search import fit_matching, held_out, prepare

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
pair, config, match, cancel, name = Path(args[0]), args[1], args[2], args[3], args[4]
cfg = DecipherConfig.from_yaml(Path(config))
cfg = replace(
    cfg,
    lang_model=opt.get("lang", cfg.lang_model),
    frame_model=opt.get("frame", cfg.frame_model),
    inverse_tau=float(opt.get("tau", cfg.inverse_tau)),
    inverse_graph=opt.get("graph", "1" if cfg.inverse_graph else "0") == "1",
    inverse_compat=opt.get("compat", "1" if cfg.inverse_compat else "0") == "1",
    inverse_support=opt.get("support", "1" if cfg.inverse_support else "0") == "1",
    sort_episodes=opt.get("sort", "1" if cfg.sort_episodes else "0") == "1",
)
if opt.get("det", "0") == "1":  # PyTorch's deterministic algorithms, as the method (entry 138)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = False
th, pl = match.split(";")
truth = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
t0 = time.time()
D = GridDecipherer(pair, cfg, "cuda")
P = prepare(
    D,
    cancel=None if cancel == "-" else torch.load(cancel, weights_only=False),
    cancel_args={"n": 100, "n_ctx": 32, "ctx_sent": 12},
    log=lambda s: None,
)
KW = {"sampler": "v2", "fused": True, "cache": False, "estep": "exact"}
f, dec, g = fit_matching(P, truth, log=lambda s: None, **KW)
sel = held_out(dec, g, P.select)
dec.set_summary(g)
frames, positions = [], []
for bt in P.score:
    for e, pk in enumerate(dec.decode(bt)):
        frames.append(P.G.rep_frames[np.array(pk)])
        positions.append(bt.ends[e][: len(pk)])
out = pair / "align" / name
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    out / "finalist-0.npz", frames=np.concatenate(frames), positions=np.concatenate(positions)
)
m = {"things": list(truth.things), "places": list(truth.places)}
variant = {
    "lang": cfg.lang_model,
    "tau": cfg.inverse_tau,
    "graph": cfg.inverse_graph,
    "compat": cfg.inverse_compat,
    "support": cfg.inverse_support,
    "sort": cfg.sort_episodes,
}
summary = {
    "matching": m,
    "finalists": [{"finalist": 0, "score": sel, "matching": m}],
    "selected": 0,
    "decisions": [],
    "variant": variant,
}
(out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"VARIANT {name} lang={cfg.lang_model} tau={cfg.inverse_tau} graph={cfg.inverse_graph} "
      f"compat={cfg.inverse_compat} support={cfg.inverse_support} sort={cfg.sort_episodes}: "
      f"held-out {sel:.4f} ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
