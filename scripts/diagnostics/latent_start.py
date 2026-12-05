"""Prototype (development pairs only; nothing here reads hidden/): a matching-free starting
summary model, fitted from the summaries alone (the time-blind mixture over the frame stream's
unit views, ``align.latent.fit_latent``, as ``summary_first`` does), saved for hmm_em.py. GPU.

    uv run python scripts/diagnostics/latent_start.py PAIR CONFIG OUT [restarts=R] [iterations=N]
"""

import sys
from pathlib import Path

import torch

from grounding.align.decipher import (
    DecipherConfig,
    GridDecipherer,
    make_batches,
    sample,
    standardise,
)
from grounding.align.latent import fit_latent, prune
from grounding.models.train import load_model
from grounding.runs.record import read_record

pair, out = Path(sys.argv[1]), Path(sys.argv[3])
cfg = DecipherConfig.from_yaml(Path(sys.argv[2]))
opt = dict(a.split("=", 1) for a in sys.argv[4:] if "=" in a)
dev = "cuda"
D = GridDecipherer(pair, cfg, dev)
eps = sample(D.lang, read_record(pair / "data").seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, dev)
batches = make_batches(D.lang, eps["fit"], cfg, lm, dev)
standardise(batches)
del lm
z = torch.cat([b.z[b.real] for b in batches])
views, prior = prune(*D.unit_prior())
first = fit_latent(
    z,
    views,
    prior,
    iterations=int(opt.get("iterations", 60)),
    restarts=int(opt.get("restarts", 4)),
    seed=cfg.seed,
)
print(f"LATENT summaries alone: loglik {first.loglik:.4f}", flush=True)
torch.save({"gauss": first.gauss}, out)
print(f"LATENT saved {out}", flush=True)
