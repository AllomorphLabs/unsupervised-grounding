"""Where the remaining errors are (diagnosis; reads a joint_exact.py dump= file with predictions and
the true states). For every column of the state array (agent places, hunger, each object's location
parts): the error rate overall and by sentences since that column last changed in the truth (lag 0:
the sentence at the change, mostly the language reporting it a sentence later; long lags: nothing
said
about it for a while). Rows are in stream order; an episode's first row starts a new count.

    uv run python scripts/diagnostics/error_types.py DUMP.pt [names=...]
"""

import sys

import numpy as np
import torch

d = torch.load(sys.argv[1], weights_only=False)
pred, truth, pos = np.asarray(d["pred"]), np.asarray(d["truth"]), np.asarray(d["positions"])
opt = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
names = opt.get("names", "A place,B place,A hungry,B hungry").split(",")
new_ep = np.r_[True, np.diff(pos) < 0]  # a position going backwards starts a new episode
bins = ((0, 1), (1, 3), (3, 8), (8, 10**9))
print(
    f"{d['label']}: {len(pred)} sentences; exact-state accuracy (not up to symmetry) "
    f"{np.mean((pred == truth).all(1)):.3f}"
)
tot_err = 0
for c in range(truth.shape[1]):
    t, p = truth[:, c], pred[:, c]
    since = np.zeros(len(t), int)
    for r in range(len(t)):
        since[r] = 0 if (new_ep[r] or t[r] != t[r - 1]) else since[r - 1] + 1
    err = t != p
    tot_err += err.sum()
    nm = names[c] if c < len(names) else f"col {c}"
    parts = []
    for lo, hi in bins:
        m = (since >= lo) & (since < hi)
        if m.sum():
            parts.append(
                f"[{lo},{hi if hi < 10**9 else 'inf'}): {err[m].mean():.3f} (share of its errors "
                f"{err[m].sum() / max(err.sum(), 1):.2f})"
            )
    print(f"{nm:10s} error {err.mean():.3f}  " + "  ".join(parts))
