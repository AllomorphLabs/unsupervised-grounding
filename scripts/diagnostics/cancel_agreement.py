"""Agreement of two cancellation matrices: each sentence's strongest cancellers (top 1, top 3) and
the row-by-row rank correlation."""

import sys

import numpy as np
import torch

A, B = (torch.load(f, weights_only=False)["R"].numpy() for f in sys.argv[1:3])
n = len(A)
off = ~np.eye(n, dtype=bool)


def top(R, k):
    R = np.where(off, R, np.inf)
    return [set(np.argsort(R[i])[:k]) for i in range(n)]


def sp(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return np.corrcoef(rx, ry)[0, 1]


o1 = np.mean([len(a & b) for a, b in zip(top(A, 1), top(B, 1), strict=True)])
o3 = np.mean([len(a & b) / 3 for a, b in zip(top(A, 3), top(B, 3), strict=True)])
rho = np.median([sp(A[i][off[i]], B[i][off[i]]) for i in range(n)])
print(f"CANCEL AGREEMENT {sys.argv[3]}: top-1 {o1:.0%}, top-3 {o3:.0%}, rank correlation {rho:.2f}")
