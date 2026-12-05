"""Probe (speculative frame sampling): how many rounds would a speculative sampler need, and how
much faster could it be?

Speculative sampling with the previous frame as the draft: one parallel pass of the joint head gives
every value's probability given the draft; values are accepted in order (each with its own
probability) up to the first rejection, which flips that value (values are yes/no), and the pass is
repeated from there. Every value is still drawn from its own conditional, so the frames have exactly
the plain sampler's distribution. With yes/no values, a frame needs 1 + (number of values that
differ from the draft) rounds. This samples next frames from a pair's trained frame model on real
histories, counts those differences, and times one parallel pass of the joint head against the
sequential sampler at a filter batch's size (8,192 rows). GPU.

    uv run python scripts/diagnostics/speculative_probe.py PAIR [episodes]
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from grounding.data.load import load_obs
from grounding.models.train import load_model

pair = Path(sys.argv[1])
n_eps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
fm = load_model(pair / "models" / "obs-joint", "cuda").eval()
obs = load_obs(pair / "data")
starts = np.append(obs.episode_start, len(obs.frames))
gen = torch.Generator(device="cuda").manual_seed(0)
diffs = []
H, X = [], []
with torch.no_grad():
    for e in range(n_eps):
        fr = torch.tensor(obs.frames[starts[e] : starts[e + 1]], dtype=torch.float32, device="cuda")
        if len(fr) < 2:
            continue
        h = fm.context(fr[None, :-1])[0]  # context after each frame
        nxt = fm.sample_next(h, gen)
        diffs.append((nxt != fr[:-1]).sum(1).cpu())
        H.append(h)
        X.append(fr[:-1])
    d = torch.cat(diffs).float()
    rounds = 1 + d
    print(
        f"{pair}: {len(d)} sampled frames; values differing from the previous frame: mean "
        f"{d.mean():.2f}, median {d.median():.0f}, 90% {d.quantile(0.9):.0f}, max {d.max():.0f}; "
        f"rounds a frame: mean {rounds.mean():.2f}",
        flush=True,
    )
    # timing at a filter batch's size
    h8 = torch.cat(H)[:8192]
    x8 = torch.cat(X)[:8192]
    reps = 8192 // len(h8) + 1
    h8, x8 = h8.repeat(reps, 1)[:8192], x8.repeat(reps, 1)[:8192]

    def timed(f, n=10):
        f()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return 1000 * (time.perf_counter() - t) / n

    tp = timed(lambda: fm.next_logits(h8, x8))
    fm.sampler_kernel, fm.share_context = 1, True  # the fast path the search uses
    ts = timed(lambda: fm.sample_next(h8, gen))
    print(
        f"  one parallel pass of the joint head (8,192 rows): {tp:.2f} ms; the sequential "
        f"sampler: {ts:.2f} ms; speculative at {rounds.mean():.2f} rounds ~ "
        f"{tp * rounds.mean():.2f} ms ({ts / (tp * rounds.mean()):.1f}x)",
        flush=True,
    )
