"""Where a language-model training step's time goes, at a real pair's sizes.

Builds the frozen language config's model on a pair's data, runs some training steps as
``train.train`` does (deterministic, bfloat16 autocast, the plain step), and prints the top GPU
kernels by time with torch.profiler, plus milliseconds a step. Nothing is saved.

    uv run python scripts/diagnostics/train_step_profile.py PAIR [steps] [config]
"""

import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import grounding.models.train as T
from grounding.models.transformer import ModelConfig

pair = Path(sys.argv[1])
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 40
cfg = T.ModelsConfig.from_yaml(
    Path(sys.argv[3] if len(sys.argv) > 3 else "configs/lang-50k-steps.yaml")
)
det = os.environ.get("DET", "1") == "1"
dev = torch.device("cuda")
if det:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
rng = np.random.default_rng(0)
data = T.Batches("lang", pair / "data", dev, 0.1, 0)
model = data.make_model(ModelConfig(**{**asdict(cfg.model), "context": data.longest})).to(dev)
tc = cfg.train
opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
torch.utils.deterministic.fill_uninitialized_memory = os.environ.get("FILL") == "1"
packed = os.environ.get("PACKED") == "1"


def step():
    picks = rng.choice(len(data.train), size=tc.batch_size, replace=False)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tc.amp):
        b = data.batch([data.train[i] for i in picks])
        loss = model.loss_packed(*b) if packed else model.loss(*b)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss


for _ in range(10):
    step()
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(steps):
    step()
torch.cuda.synchronize()
print(f"{1000 * (time.perf_counter() - t) / steps:.1f} ms a step (det={det})", flush=True)
if os.environ.get("PROFILE") != "1":
    sys.exit()
from torch.profiler import ProfilerActivity, profile  # noqa: E402

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(10):
        step()
    torch.cuda.synchronize()
print(
    prof.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=30, max_name_column_width=70
    )
)
