"""Check (decision 32): does multiplying only the sampled prefix of the frame give, bit for bit,
what the full multiplication gives in the frame model's sampler?

At value v the partial frame's columns from v on are still zero, and the hidden units computed
at v see only values before v, so ``x[:, :v] @ w1g[:, :v].T`` adds the same non-zero terms in
the same order as ``x @ w1g.T`` -- if the GPU's matrix library doesn't group the additions
differently for the shorter length. This runs both forms of the sampler loop side by side on grid
pair 1's frame model (a tuning pair), at a real filter step's size (8,192 candidates), with the
same random draws, and compares every hidden activation, logit and sampled value, then times both.

    uv run python scripts/diagnostics/sampler_prefix.py
"""

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from grounding.models.train import load_model

R = Path(__file__).resolve().parents[2]
fm = load_model(R / "runs/pilot-grid-facts/pair-001/models/obs-joint", "cuda")
j = fm.joint
plan, wo = fm._sample_plan()
n = 8192
g = torch.Generator(device="cuda").manual_seed(0)
h = torch.randn(n, j.c1.in_features, device="cuda", generator=g)


@torch.no_grad()
def sampler(prefix: bool, seed: int, keep: bool):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.zeros(n, fm.frame_size, device="cuda")
    c1, c2, co = j.c1(h), j.c2(h), j.co(h)
    a1 = torch.zeros(n, j.l1.weight.shape[0], device="cuda")
    a2 = torch.zeros(n, j.l2.weight.shape[0], device="cuda")
    logits = []
    for v in range(fm.frame_size):
        g1, w1g, b1g, g2, w2g, b2g = plan[v]
        if g1 is not None:
            pre = x[:, :v] @ w1g[:, :v].T if prefix else x @ w1g.T
            a1[:, g1] = F.gelu(pre + b1g + c1[:, g1])
        if g2 is not None:
            a2[:, g2] = F.gelu(a1 @ w2g.T + b2g + c2[:, g2])
        logit = a2 @ wo[v] + j.out.bias[v] + co[:, v]
        if keep:
            logits.append(logit.clone())
        x[:, v] = (torch.rand(n, device="cuda", generator=gen) < torch.sigmoid(logit)).float()
    return x, a1, a2, logits


ok = True
for seed in (1, 2, 3):
    full = sampler(False, seed, True)
    pref = sampler(True, seed, True)
    same = [torch.equal(full[k], pref[k]) for k in range(3)]
    same_logits = all(torch.equal(a, b) for a, b in zip(full[3], pref[3], strict=True))
    print(
        f"seed {seed}: frames {same[0]}, first layer {same[1]}, second layer {same[2]},"
        f" every logit {same_logits}",
        flush=True,
    )
    ok &= all(same) and same_logits


def timed(prefix):
    sampler(prefix, 9, False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(5):
        sampler(prefix, s, False)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / 5


tf, tp = timed(False), timed(True)
print(f"one sampling call (eager, not graphed): full {1000 * tf:.1f} ms, prefix {1000 * tp:.1f} ms")
print("PASS" if ok else "FAIL")
