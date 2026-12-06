"""C on the GPU (scratch): the packed summary decoder's loss vs the padded one, real packed
attention, bfloat16 autocast as in training, eager, a real batch of the main pair."""

from pathlib import Path

import numpy as np
import torch

from grounding.models.train import Batches, plan_packed
from grounding.models.transformer import LanguageModel, ModelConfig

torch.manual_seed(0)
B = Batches("lang", Path("runs/rehearsal-grid-facts/pair-000/data"), torch.device("cuda"), 0.1, 1)
cfg = ModelConfig(
    layers=6, width=256, heads=8, future=48, summary=64, future_layers=2, context=B.longest
)
m = LanguageModel(B.vocab, cfg, anchor=B.anchor).cuda()
rng = np.random.default_rng(0)
for k in range(3):
    picks = rng.choice(len(B.train), 32, replace=False)
    spans = [B.train[i] for i in picks]
    t = max(b - a for a, b in spans)
    host = torch.full((32, t), B.vocab, dtype=torch.int64)
    for i, (a, b) in enumerate(spans):
        host[i, : b - a] = B.data[a:b]
    _, i1 = plan_packed(host, B.vocab, B.anchor, B.longest, np.random.default_rng(k))
    _, i2 = plan_packed(host, B.vocab, B.anchor, B.longest, np.random.default_rng(k), future=48)
    i1 = [x.cuda() for x in i1]
    i2 = [x.cuda() for x in i2]
    with torch.autocast(
        "cuda", dtype=torch.bfloat16
    ):  # the packed attention kernel takes 16-bit inputs only
        l1 = m.loss_planned(*i1, longest=B.longest)
        l2 = m.loss_planned(*i2, longest=B.longest)
    print(
        f"CHECK_C batch {k}: padded {float(l1):.6f} packed {float(l2):.6f} "
        f"rel {abs(float(l1 - l2)) / float(l1):.2e}",
        flush=True,
    )
