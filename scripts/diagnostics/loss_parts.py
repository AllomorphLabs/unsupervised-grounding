"""A language model's held-out loss split into its two parts (diagnosis; log entry 141): next-token
prediction, and the summary's prediction of the next ``future`` tokens at sentence ends (the
predictive-state head the method reads). Eager, padded, float32, evenly spaced sentence ends, so the
numbers compare across training recipes.

    uv run python scripts/diagnostics/loss_parts.py PAIR MODEL [MODEL ...] [n=256]
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from grounding.models.train import Batches, load_model

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
pair, names = Path(args[0]), args[1:]
n = int(opt.get("n", 256))
dev = torch.device("cpu")
data = Batches("lang", pair / "data", dev, 0.05, 0)
spans = data.held_out[:n]
for name in names:
    model = load_model(pair / "models" / name, "cpu").eval()
    tok_sum = tok_n = fut_sum = fut_n = 0.0
    with torch.no_grad():
        for i in range(0, len(spans), 32):
            b = data.batch(spans[i : i + 32])
            tokens, host = b[0], (b[1] if len(b) > 1 else None)
            h = model.backbone(model.embed(tokens))
            logits = model.head(h[:, :-1])
            tgt = tokens[:, 1:]
            ce = F.cross_entropy(
                logits.reshape(-1, model.vocab), tgt.reshape(-1), ignore_index=model.pad,
                reduction="sum",
            )  # fmt: skip
            tok_sum += float(ce)
            tok_n += int((tgt != model.pad).sum())
            rows, cols = model._anchors(tokens, host=host)
            padded = F.pad(tokens, (0, model.future), value=model.pad)
            fut = padded[rows[:, None], cols[:, None] + 1 + torch.arange(model.future)]
            x = torch.cat(
                [model.up(model.down(h[rows, cols]))[:, None], model.future_embed(fut[:, :-1])], 1
            )
            fl = model.future_head(model.future_decoder(x))
            fce = F.cross_entropy(
                fl.reshape(-1, model.vocab), fut.reshape(-1), ignore_index=model.pad,
                reduction="none",
            ).view(fut.shape)  # fmt: skip
            fut_sum += float(fce.sum())
            fut_n += int((fut != model.pad).sum())
    print(
        f"{name}: next-token {tok_sum / tok_n:.4f}, summary's future {fut_sum / fut_n:.4f} "
        f"({tok_n:.0f} and {fut_n:.0f} tokens)",
        flush=True,
    )
