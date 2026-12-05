"""Check (decision 32): is the sampler kernel exact for a model shape, without a trained model?

The library's summation orders depend on the matrix shapes, not on the weights' values, so an
untrained joint frame model of the shape (frame values, the config's hidden units) is enough to
check ``ORDERS`` for it: draws next frames from random contexts with the plain sampler and the
kernel, and compares every sample and hidden unit. Reports the first value that differs and which
layers' units differ, to locate a wrong order. GPU; seconds.

    uv run python scripts/diagnostics/sampler_shape_exact.py FRAME_VALUES CONFIG
    (e.g. 270 configs/grid-frame-model.yaml, 56 configs/state-frame-model.yaml)
"""

import sys

import torch
import yaml

from grounding.models import sampler_kernel
from grounding.models.transformer import FrameModel, ModelConfig

d = int(sys.argv[1])
raw = yaml.safe_load(open(sys.argv[2], encoding="utf-8"))
# Rows of each call (the library picks its kernels, and so its orders, by row count): the filter's
# 32 particles x 4 candidates per episode, for batches of 64 episodes and smaller last batches.
ROWS = [int(a) for a in sys.argv[3].split(",")] if len(sys.argv) > 3 else [8192]
cfg = ModelConfig(**{**raw["model"], "context": 64})
torch.manual_seed(0)
fm = FrameModel(d, cfg).cuda().eval()
with torch.no_grad():  # weights of a trained model's size, so the logits aren't all tiny
    for p in fm.joint.parameters():
        p.mul_(3.0)
H = fm.joint.l1.weight.shape[0]
print(f"frame {d}, hidden {H}, orders {sampler_kernel.ORDERS.get((d, H))}", flush=True)
j = fm.joint


def plain(h, seed, repeat):
    """The plain sampler's loop (as ``FrameModel._sample_eager``), with its hidden units."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    c1, c2, co = fm._contexts(h, repeat)
    m = c1.shape[0]
    x = torch.zeros(m, d, device="cuda")
    p_, wo = fm._sample_plan()
    a1 = torch.zeros(m, H, device="cuda")
    a2 = torch.zeros(m, H, device="cuda")
    for v in range(d):
        g1, w1g, b1g, g2, w2g, b2g = p_[v]
        if g1 is not None:
            a1[:, g1] = torch.nn.functional.gelu(x @ w1g.T + b1g + c1[:, g1])
        if g2 is not None:
            a2[:, g2] = torch.nn.functional.gelu(a1 @ w2g.T + b2g + c2[:, g2])
        logit = a2 @ wo[v] + j.out.bias[v] + co[:, v]
        x[:, v] = (torch.rand(m, device="cuda", generator=g) < torch.sigmoid(logit)).float()
    return x, a1, a2


bad = 0
for rows in ROWS:
    for seed, repeat in ((0, 4), (1, 1)):
        g = torch.Generator(device="cuda").manual_seed(seed)
        h = torch.randn(rows // repeat, cfg.width, device="cuda", generator=g) * 2
        with torch.no_grad():
            x0, a10, a20 = plain(h, seed, repeat)
            x1, a11, a21 = sampler_kernel.sample_kernel(
                fm, h, torch.Generator(device="cuda").manual_seed(seed), repeat, debug=True
            )
        n1, n2 = int((a10 != a11).sum()), int((a20 != a21).sum())
        nx = int((x0 != x1).sum())
        ok = nx == 0 and n1 == 0 and n2 == 0
        bad += not ok
        print(
            f"rows {rows} seed {seed} repeat {repeat}: {'identical' if ok else 'DIFFERENT'} "
            f"(samples {nx}, "
            f"first-layer units {n1}, second-layer units {n2}; ones {float(x0.mean()):.3f})",
            flush=True,
        )
print("all identical" if not bad else f"{bad} differ")
sys.exit(1 if bad else 0)
