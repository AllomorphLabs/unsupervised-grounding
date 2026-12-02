"""Check (decision 32): does the co-occurrence control's nearest-source memo leave its filter passes
bit for bit the same, and how much faster are they?

Builds the control (``configs/grid-frozen-v2-cooccurrence.yaml``) on grid pair 1 of
pilot-grid-facts (a tuning pair) twice, with the memo off and on, and runs three filter passes
over 64 fit episodes with each (later passes find more frames in the memo), comparing every pass's
fingerprint (log-likelihood and particle paths) and timing them.

    uv run python scripts/diagnostics/cooccurrence_exact.py
"""

import hashlib
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, make_batches, make_fit, sample
from grounding.runs.record import read_record

R = Path(__file__).resolve().parents[2]
pair = R / "runs/pilot-grid-facts/pair-001"
cfg = replace(
    DecipherConfig.from_yaml(R / "configs/grid-frozen-v2-cooccurrence.yaml"), train_episodes=64
)


def passes(memo: bool):
    os.environ["GROUNDING_SOURCE_MEMO"] = "1" if memo else ""
    D = GridDecipherer(pair, cfg, "cuda")
    eps = sample(D.lang, read_record(pair / "data").seed, cfg)
    batches = make_batches(D.lang, eps["fit"], cfg, None, "cuda")
    f = make_fit(D, sorted(D.matchings(), key=D.count_mismatch)[0])
    out = []
    for p in range(3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        paths, ll = f.run(batches, seed=7 + p)
        torch.cuda.synchronize()
        h = hashlib.sha256()
        for _b, traj, mv in paths:
            h.update(traj.cpu().numpy().tobytes())
            h.update(mv.cpu().numpy().tobytes())
        out.append((h.hexdigest()[:16], ll, time.perf_counter() - t))
    return out


off, on = passes(False), passes(True)
bad = 0
for p, (a, b) in enumerate(zip(off, on, strict=True)):
    same = a[:2] == b[:2]
    bad += not same
    print(
        f"pass {p + 1}: {'identical' if same else 'DIFFERENT'}; off {a[2]:.1f}s, on {b[2]:.1f}s",
        flush=True,
    )
if bad:
    sys.exit(f"{bad} passes differ")
print("all identical")
