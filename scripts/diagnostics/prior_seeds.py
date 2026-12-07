"""What each prior seeds (diagnosis, spent development pairs only; log entry 139): the true
matching fitted once with one language model's summaries and prior, then each given prior applied
to a copy of the fitted tables, printing which sentences it adds to which fact's ending, glossed
from the pair's hidden key. One fit per process (entry 137).

    uv run python scripts/diagnostics/prior_seeds.py PAIR CONFIG "things;places" LANG FRAME
        CANCEL_FIT CANCEL_A [CANCEL_B ...]
"""

import copy
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.align.exact.inverse import InversePrior
from grounding.align.exact.search import fit_matching, prepare

pair, config, match, lang, frame, cancel_fit = sys.argv[1:7]
others = sys.argv[7:]
pair = Path(pair)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.utils.deterministic.fill_uninitialized_memory = False
cfg = replace(DecipherConfig.from_yaml(Path(config)), lang_model=lang, frame_model=frame)
th, pl = match.split(";")
truth = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
D = GridDecipherer(pair, cfg, "cuda")
P = prepare(D, cancel=torch.load(cancel_fit, weights_only=False), log=lambda s: None)
f, dec, g = fit_matching(
    P, truth, log=lambda s: None, sampler="v2", fused=True, cache=False, estep="exact"
)
key = json.loads((pair / "data" / "hidden" / "key.json").read_text(encoding="utf-8"))["lang"]
stem = {v: k for k, v in key["stems"].items()}
suf = {v: k for k, v in key["suffixes"].items()}


def gloss(text: str) -> str:
    out = []
    for w in text.split():
        m = re.fullmatch(r"-?(\w+)", w)
        t = m.group(1) if m else w
        out.append(stem.get(t) or ("-" + suf[t] if t in suf else w))
    return " ".join(out)


units = D.units.units
print("UNITS", [str(u) for u in units], flush=True)
for c in [cancel_fit, *others]:
    inv = InversePrior(torch.load(c, weights_only=False), P.G, P.inverse.dev)
    for compat in (False, True):
        lines = inv.apply(
            copy.deepcopy(f),
            D.U,
            tau=cfg.inverse_tau,
            compat=compat,
            units=units,
            log=lambda s: None,
        )
        print(f"PRIOR {Path(c).name} compat={compat}", flush=True)
        for line in lines:
            print("  " + re.sub(r"'([^']+)'", lambda m: f"'{gloss(m.group(1))}'", line), flush=True)

# Detail: for each fact whose onset the tables read confidently, the leading candidate endings by
# the share they leave, with the tables' best reading of each and the probability their reading
# puts on changes the world graph allows as the fact switches off.
names = [f"+{u}" for u in units] + [f"-{u}" for u in units]
for c in [cancel_fit, *others]:
    inv = InversePrior(torch.load(c, weights_only=False), P.G, P.inverse.dev)
    U, J_ = D.U, f.t.pc.shape[0]
    lift = torch.zeros(len(inv.cands), 2 * U, device=inv.dev)
    for i, sent in enumerate(inv.cands):
        for j, w in enumerate(list(sent)[:J_]):
            l0, l1 = float(f.t.lam[j, 0]), float(f.t.lam[j, 1])
            lift[i] += torch.log(l0 * f.t.p0[j][w] + l1 * f.t.pc[j][: 2 * U, w] + 1e-12)
    lift = torch.where(inv.occ[None], lift, torch.full_like(lift, -1e9))
    post = torch.softmax(lift, 1)
    best = post.argmax(1)
    print(f"DETAIL {Path(c).name}", flush=True)
    for u in range(U):
        bundle = torch.nonzero((inv.co[u] > 0.5) & (inv.co[:, u] > 0.5)).flatten()
        bundle = torch.unique(torch.cat([bundle, torch.tensor([u], device=inv.dev)]))
        col = post[:, bundle].sum(1)
        s_on = int(col.argmax())
        if float(col[s_on]) < 0.5:
            continue
        ok = inv.co[U + u] > 0
        ok[U + u] = True
        r = inv.R[s_on]
        print(f" {names[u]} onset '{gloss(inv.words[s_on])}'", flush=True)
        for k in torch.argsort(r)[:5].tolist():
            top2 = torch.argsort(-post[k])[:2].tolist()
            print(f"   r={float(r[k]):+.2f} '{gloss(inv.words[k])}' reads "
                  + ", ".join(f"{names[t]} {float(post[k, t]):.2f}" for t in top2)
                  + f"; allowed mass {float(post[k, ok].sum()):.2f}", flush=True)  # fmt: skip
