"""Check (speculative frame sampling): does ``sample_next_speculative`` draw from the same
distribution as the plain sampler, and how fast is it at a filter batch's size?

From a pair's trained frame model and real histories: many next frames per context by each
sampler; compares each value's frequency of yes (and how many values differ from the draft) between
them, against the sampling noise; then times both at 8,192 rows (4 candidates for each of 2,048
contexts, as the filter draws). GPU.

    uv run python scripts/diagnostics/speculative_check.py PAIR
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from grounding.data.load import load_obs
from grounding.models.train import load_model

pair = Path(sys.argv[1])
fm = load_model(pair / "models" / "obs-joint", "cuda").eval()
obs = load_obs(pair / "data")
starts = np.append(obs.episode_start, len(obs.frames))
H, X = [], []
with torch.no_grad():
    for e in range(60):
        fr = torch.tensor(obs.frames[starts[e] : starts[e + 1]], dtype=torch.float32, device="cuda")
        H.append(fm.context(fr[None, :-1])[0])
        X.append(fr[:-1])
h, x = torch.cat(H)[:2048], torch.cat(X)[:2048]
g1 = torch.Generator(device="cuda").manual_seed(1)
g2 = torch.Generator(device="cuda").manual_seed(2)
reps = 64
a = torch.stack([fm.sample_next(h, g1) for _ in range(reps)])  # reps x n x d
b = torch.stack([fm.sample_next_speculative(h, x, g2) for _ in range(reps)])
fa, fb = a.mean(0), b.mean(0)  # per context and value
se = torch.sqrt((fa * (1 - fa) + fb * (1 - fb)) / reps).clamp(min=1e-6)
z = ((fa - fb) / se)[(fa > 0) | (fb > 0)]
da = (a != x[None]).sum(-1).float().mean()
db = (b != x[None]).sum(-1).float().mean()
print(f"per-value frequencies: z-scores of the differences, mean {z.mean():+.3f}, sd {z.std():.3f} "
      f"(same distribution: about 0 and 1), |z| > 4: {int((z.abs() > 4).sum())} of {len(z)}; "
      f"values differing from the draft: plain {da:.3f}, speculative {db:.3f}",
      flush=True)  # fmt: skip
h8, x8 = h.repeat_interleave(4, 0), x
fm.sampler_kernel, fm.share_context = 1, True


def timed(f, n=10):
    f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / n


tk = timed(lambda: fm.sample_next(h, g1, repeat=4))
ts = timed(lambda: fm.sample_next_speculative(h, x, g2, repeat=4))
print(
    f"8,192 rows: sampler kernel {tk:.2f} ms, speculative {ts:.2f} ms ({tk / ts:.2f}x)", flush=True
)
