"""Diagnostic (uses hidden/ to score; development pairs only): do classifiers trained on the fit's
own decoded states read the facts from the summaries better than those labels do?

The score episodes' summaries, the fit's decoded state for each sentence (halves_confusion.py's
confusion_fit.npz, the method's own output) and the true states (scoring only). Per fact (each
agent's place and hunger, each object's location as one class), a classifier from the summary to
the fact is trained on half the episodes with the fit's labels, and tested on the other half
against the truth, beside the fit's labels on that same half: if it beats them, it denoises, and
realigning with it and retraining (the speech-recognition hybrid's loop) can climb. Linear and a
small two-layer network; with each sentence's summary alone, and with the previous one appended.
GPU.

    uv run python scripts/diagnostics/probe_denoise.py PAIR CONFIG CONFUSION_FIT_NPZ
"""

import sys
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import (
    DecipherConfig,
    GridDecipherer,
    make_batches,
    sample,
    standardise,
)
from grounding.analysis.score import _world_spec, components
from grounding.models.train import load_model
from grounding.runs.record import read_record
from grounding.sim.worlds import make_world

pair = Path(sys.argv[1])
cfg = DecipherConfig.from_yaml(Path(sys.argv[2]))
conf = np.load(sys.argv[3])
dev = "cuda"
D = GridDecipherer(pair, cfg, dev)
data = pair / "data"
eps = sample(D.lang, read_record(data).seed, cfg)
lm = load_model(pair / "models" / cfg.lang_model, dev)
fitb = make_batches(D.lang, eps["fit"], cfg, lm, dev)
mu, sd = standardise(fitb)
score = make_batches(D.lang, eps["score"], cfg, lm, dev)
standardise(score, mu, sd)
del lm
world = make_world(**_world_spec(pair))

# summaries in decode order (as GridFitMixin.decode: batch by batch, episode by episode)
Z, Zp, EP = [], [], []
k = 0
for b in score:
    zz = b.z.permute(1, 0, 2)  # Be x Tm x Dz
    for e in range(zz.shape[0]):
        n = int(b.real[:, e].sum())
        Z.append(zz[e, :n])
        Zp.append(torch.cat([zz[e, :1], zz[e, : n - 1]]))
        EP.append(np.full(n, k))
        k += 1
Z, Zp, EP = torch.cat(Z), torch.cat(Zp), np.concatenate(EP)
pred, truth = conf["pred"], conf["truth"]
assert len(pred) == len(Z), (len(pred), len(Z))
half = EP % 2 == 0
tr, te = torch.tensor(half, device=dev), torch.tensor(~half, device=dev)
print(f"PROBE sentences {len(Z)}; train half {int(half.sum())}, test half {int((~half).sum())}",
      flush=True)  # fmt: skip


def classes(a, cols):
    keys = [tuple(r) for r in a[:, cols].tolist()]
    return keys


def train(X, y, n_cls, hidden):
    gen = torch.Generator(device=dev).manual_seed(0)
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(),
                                  torch.nn.Linear(hidden, n_cls)).to(dev)  # fmt: skip
    else:
        net = torch.nn.Linear(X.shape[1], n_cls).to(dev)
    for p_ in net.parameters():
        torch.nn.init.normal_(p_, 0, 0.02, generator=gen)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(600):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(X), y)
        loss.backward()
        opt.step()
    return net


for name, cols in components(world).items():
    vocab = sorted(set(classes(pred, cols)) | set(classes(truth, cols)))
    idx = {v: i for i, v in enumerate(vocab)}
    yp = torch.tensor([idx[v] for v in classes(pred, cols)], device=dev)
    yt = torch.tensor([idx[v] for v in classes(truth, cols)], device=dev)
    label_acc = float((yp[te] == yt[te]).float().mean())
    row = [f"labels {label_acc:.3f}"]
    for feats, fl in ((Z, "z"), (torch.cat([Z, Zp], 1), "z+prev")):
        for hidden, hl in ((0, "linear"), (128, "mlp")):
            net = train(feats[tr], yp[tr], len(vocab), hidden)
            with torch.no_grad():
                acc = float((net(feats[te]).argmax(1) == yt[te]).float().mean())
            row.append(f"{hl} {fl} {acc:.3f}")
    print(f"PROBE {name:15s} " + "  ".join(row), flush=True)
