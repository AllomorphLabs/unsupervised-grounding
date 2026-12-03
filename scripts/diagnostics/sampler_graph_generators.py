"""Check: does the recorded frame sampler draw from each pass's own generator?

A fit makes a new random generator for every filter pass, seeded from its settings. The sampler's
CUDA-graph recording draws from the generator it was recorded with, and was cached by
``id(generator)``; Python often gives a new generator the id of one just freed, and the stale
recording then drew from the old generator's state, not the new seed. This samples from the same
contexts in several passes, each with a new generator of the same seed, and compares every pass
with eager sampling (no recording). Plain sampler, then the sampler kernel. GPU; seconds.

    uv run python scripts/diagnostics/sampler_graph_generators.py [pair]
"""

import sys
from pathlib import Path

import torch

from grounding.models.train import load_model

R = Path(__file__).resolve().parents[2]
pair = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "runs/pilot-grid-facts/pair-001"
fm = load_model(pair / "models" / "obs-joint", "cuda")
h = torch.randn(2048, fm.backbone.cfg.width, device="cuda", generator=torch.Generator("cuda"))
bad = 0
for kernel in (False, True):
    fm.sampler_kernel = int(kernel)
    fm.share_context = kernel
    fm.__dict__.pop("_graphs", None)
    fm.use_graph = False
    g = torch.Generator(device="cuda").manual_seed(7)
    want = [fm.sample_next(h, g, repeat=4) for _ in range(2)]
    fm.use_graph = True
    seen = set()
    for p in range(5):
        g = torch.Generator(device="cuda").manual_seed(7)
        reused = id(g) in seen
        seen.add(id(g))
        got = [fm.sample_next(h, g, repeat=4) for _ in range(2)]
        same = all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
        bad += not same
        print(
            f"{'kernel' if kernel else 'plain'} pass {p}: "
            f"{'a freed generator id' if reused else 'a new id'}, "
            f"{'same as eager' if same else 'DIFFERENT from eager'}",
            flush=True,
        )
        del g, got
sys.exit(1 if bad else 0)
