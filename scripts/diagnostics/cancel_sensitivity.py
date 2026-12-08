"""How much does a fit depend on which language model's cancellation matrix it reads (diagnosis)?
Two language models trained the same way agree on their matrices only partly (entry 132), so the
matrix adds variation between pairs. Here one pair is prepared once, with its own models, and the
true matching is fitted (the method's full schedule) once per matrix: its own, and others made from
other language models. Each fit's decoded held-out episodes are written as the runner writes them,
for the decipher scorer (score_by_image.py). Its own matrix is saved as the first one.

    uv run python scripts/diagnostics/cancel_sensitivity.py PAIR CONFIG "things;places" NAME
        OWN_OUT.pt OTHER.pt [OTHER.pt ...] [lang=NAME frame=NAME]
"""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact.cancel import cancellation_matrix
from grounding.align.exact.inverse import InversePrior
from grounding.align.exact.search import fit_matching, held_out, prepare
from grounding.models.train import load_model

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
pair, config, match, name, own_out = (Path(args[0]), args[1], args[2], args[3], Path(args[4]))
others = [Path(a) for a in args[5:]]
cfg = DecipherConfig.from_yaml(Path(config))
cfg = replace(cfg, lang_model=opt.get("lang", cfg.lang_model),
              frame_model=opt.get("frame", cfg.frame_model))  # fmt: skip
th, pl = match.split(";")
truth = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
D = GridDecipherer(pair, cfg, "cuda")
t0 = time.time()
lm = load_model(pair / "models" / cfg.lang_model, "cuda")
own = cancellation_matrix(D.lang, lm.eval(), dev="cuda", n=100, n_ctx=32, ctx_sent=12)
del lm
torch.save(own, own_out)
P = prepare(D, cancel=own, log=lambda s: None)
print(f"CANCELSENS prepared ({time.time() - t0:.0f}s)", flush=True)
KW = {"sampler": "v2", "fused": True, "cache": False, "estep": "exact"}
for k, src in enumerate([own_out, *others]):
    M = own if k == 0 else torch.load(src, weights_only=False)
    Pk = replace(P, inverse=InversePrior(M, P.G, "cuda"))
    f, dec, g = fit_matching(Pk, truth, log=lambda s: None, **KW)
    sel = held_out(dec, g, Pk.select)
    dec.set_summary(g)
    frames, positions = [], []
    for bt in Pk.score:
        for e, pk in enumerate(dec.decode(bt)):
            frames.append(Pk.G.rep_frames[np.array(pk)])
            positions.append(bt.ends[e][: len(pk)])
    out = pair / "align" / f"{name}-{k}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "finalist-0.npz", frames=np.concatenate(frames),
                        positions=np.concatenate(positions))  # fmt: skip
    m = {"things": list(truth.things), "places": list(truth.places)}
    (out / "summary.json").write_text(json.dumps({
        "matching": m, "finalists": [{"finalist": 0, "score": sel, "matching": m}], "selected": 0,
        "decisions": [], "cancellation_matrix": str(src)}, indent=2), encoding="utf-8")  # fmt: skip
    print(f"CANCELSENS {k} {src.name}: held-out {sel:.4f} -> align/{out.name} "
          f"({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
