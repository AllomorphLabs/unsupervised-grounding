"""Probe (decision 32): does each row of the filter's library calls come out the same whatever
the number of rows in the call?

If it does, the filter can work on fewer rows (only live particles, only distinct particles, or a
fixed number of rows without waiting for the GPU to say how many moved) and give the same numbers
bit for bit. The risk is only that the matrix library picks another kernel, with another
summation order, for another number of rows.

From a tuning pair's fit (grid pair 1 of pilot-grid-facts, after iteration 8, as
``filter_exact.py``), runs one filter step's worth of inputs through each library call the filter
makes on all 2,048 or 8,192 rows, then on random subsets of many sizes, and compares the subset's
rows with the same rows of the full call:

- the frame model's context of a new frame (``context_at``: its linear layers and attention),
- the frame model's probability of edited frames (``log_prob_next``: the joint head's layers),
- the summary model's terms (``Gauss.logp``).

Prints, for each call and subset size, whether every row is identical. GPU only; seconds.

    uv run python scripts/diagnostics/rows_independence_probe.py [pair]
"""

import json
import sys
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, Gauss, GridDecipherer, GridMatching, make_fit
from grounding.models.train import load_model

R = Path(__file__).resolve().parents[2]
pair = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "runs/pilot-grid-facts/pair-001"
fm = load_model(pair / "models/obs-joint", "cuda")
fm.eval()
gen = torch.Generator(device="cuda").manual_seed(0)
d = fm.frame_size
width = fm.embed.weight.shape[0]
Rr = 2048
SIZES = (1, 7, 31, 64, 100, 257, 512, 1000, 1500, 2047)


def subsets(n):
    for m in SIZES:
        if m < n:
            idx = torch.randperm(n, device="cuda", generator=gen)[:m].sort().values
            yield m, idx


def report(name, full_fn, sub_fn, n):
    with torch.no_grad():
        full = full_fn(torch.arange(n, device="cuda"))
        bad = []
        for m, idx in subsets(n):
            sub = sub_fn(idx)
            if not torch.equal(sub, full[idx]):
                bad.append(m)
    print(
        f"{name}: {'every subset identical' if not bad else f'DIFFERENT at sizes {bad}'}",
        flush=True,
    )


# -- the context of a new frame: a cache of 2,048 histories, one new frame each ------------------
length = 40
cache = fm.context_cache(Rr, length)
frames = (torch.rand(Rr, length, d, device="cuda", generator=gen) < 0.05).float()
with torch.no_grad():
    for t in range(length - 1):  # fill the cache with earlier frames
        fm.context_at(
            cache,
            frames[:, t],
            torch.full((Rr,), t, device="cuda"),
            torch.arange(Rr, device="cuda"),
        )
pos = torch.randint(1, length, (Rr,), device="cuda", generator=gen)
new = frames[torch.arange(Rr, device="cuda"), pos]


def ctx(idx):
    c = [[K.clone(), V.clone()] for K, V in cache]
    return fm.context_at(c, new[idx], pos[idx], idx)


report("frame model: context of a new frame", ctx, ctx, Rr)

# -- the probability of edited frames: 2,048 particles x 10 edits ------------------------------
h = torch.randn(Rr * 10, width, device="cuda", generator=gen)
nxt = (torch.rand(Rr * 10, d, device="cuda", generator=gen) < 0.05).float()
report(
    "frame model: probability of edits",
    lambda i: fm.log_prob_next(h[i], nxt[i]),
    lambda i: fm.log_prob_next(h[i], nxt[i]),
    Rr * 10,
)

# -- the summary model's terms: 8,192 unit views against summaries ------------------------------
D = GridDecipherer(
    pair, DecipherConfig.from_yaml(R / "configs/tuning/one-variant-edits.yaml"), "cuda"
)
summary = json.loads((pair / "align/decipher-split/summary.json").read_text())
mt = summary["finalists"][1]["matching"]
f = make_fit(D, GridMatching(tuple(mt["things"]), tuple(mt["places"])))
ck = pair / "align/decipher-split/checkpoints/one-variant-edits-1-0/iteration-08.pt"
f.__dict__.update(torch.load(ck, map_location="cuda", weights_only=False)["state"])
G: Gauss = f.gauss
frames2 = (torch.rand(Rr * 4, d, device="cuda", generator=gen) < 0.05).float()
u = D.view(frames2)
z = torch.randn(Rr * 4, G.Wb.shape[1], device="cuda", generator=gen)
report("summary model terms", lambda i: G.logp(u[i], z[i]), lambda i: G.logp(u[i], z[i]), Rr * 4)
