"""Where the decoded hunger is wrong (diagnosis only; reads a ``dump=`` file of joint_exact.py,
which holds predictions and the true states). For each agent: the confusion of true against
decoded hunger, and the error rate by sentences since the agent's hunger last changed (in the
truth), split by whether the last change was becoming hungry or becoming normal.

    uv run python scripts/diagnostics/hunger_errors.py DUMP.pt [n_agents=2]
"""

import sys

import numpy as np
import torch

d = torch.load(sys.argv[1], weights_only=False)
pred, truth = np.asarray(d["pred"]), np.asarray(d["truth"])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2
print(f"{d['label']}: {len(pred)} sentences")
for i in range(n):
    c = n + i
    t, p = truth[:, c], pred[:, c]
    print(
        f"agent {i}: accuracy {np.mean(t == p):.3f}; "
        f"P(read hungry | hungry) {np.mean(p[t == 1] == 1):.3f} (n {int((t == 1).sum())}), "
        f"P(read hungry | normal) {np.mean(p[t == 0] == 1):.3f} (n {int((t == 0).sum())})"
    )
    # sentences since the last change of this agent's hunger (rows are in stream order; a change
    # at the first row of an episode is not separated out, so the first bin is slightly mixed)
    since = np.zeros(len(t), dtype=int)
    last_kind = np.full(len(t), -1)
    for r in range(1, len(t)):
        if t[r] != t[r - 1]:
            since[r], last_kind[r] = 0, t[r]
        else:
            since[r], last_kind[r] = since[r - 1] + 1, last_kind[r - 1]
    for kind, name in ((1, "became hungry"), (0, "became normal")):
        row = []
        for lo, hi in ((0, 1), (1, 3), (3, 8), (8, 10**9)):
            m = (last_kind == kind) & (since >= lo) & (since < hi)
            if m.sum():
                row.append(
                    f"[{lo},{hi if hi < 10**9 else 'inf'}): err {np.mean(t[m] != p[m]):.2f} n "
                    f"{int(m.sum())}"
                )
        print(f"   since {name}: " + "; ".join(row))
