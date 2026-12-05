"""Probe (decision 32): in what order does the library form the edit proposals' frame-model pass?

``FrameModel.log_prob_next(h, nxt)`` runs the joint head over every (particle, edited frame) row,
about 61,000 rows a filter step: six linear layers (three from the context, three masked), each
with a bias, then a row sum of log-probabilities. To compute it once per distinct particle (its
rows repeat), our own kernel must reproduce, for each layer, the order the library uses at the
full row count. This runs each layer as the head does, at that count, and compares a sample of
outputs with families of orders over the layer's inputs (as ``gemm_order_search.py``), each
followed by adding the bias; it also names the library kernels. GPU only; seconds.

    uv run python scripts/diagnostics/lognext_order_probe.py [pair]
"""

import itertools
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from grounding.models.train import load_model

R = Path(__file__).resolve().parents[2]
pair = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "runs/pilot-grid-facts/pair-001"
fm = load_model(pair / "models/obs-joint", "cuda")
fm.eval()
j = fm.joint
d, width = fm.frame_size, fm.embed.weight.shape[0]
M = int(sys.argv[2]) if len(sys.argv) > 2 else 2048 * 7  # particles x edits, as a filter batch
gen = torch.Generator(device="cuda").manual_seed(0)
h = torch.randn(M, width, device="cuda", generator=gen)
nxt = (torch.rand(M, d, device="cuda", generator=gen) < 0.05).float()

SRC = r"""
extern "C" __global__ void hyp(const float* __restrict__ A, const float* __restrict__ B,
                               const float* __restrict__ bias, float* __restrict__ C,
                               int Mr, int K, int N, int S, int v, int fma, int comb) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)Mr * N) return;
    int m = i / N, c = i % N;
    const float* a = A + (long)m * K;
    const float* b = B + (long)c * K;
    float g[64];
    for (int s = 0; s < S; ++s) g[s] = 0.0f;
    for (int k = 0; k < K; ++k) {
        int s = (k / v) % S;
        g[s] = fma ? fmaf(a[k], b[k], g[s]) : __fadd_rn(g[s], __fmul_rn(a[k], b[k]));
    }
    float r;
    if (comb == 3) {  // the bias into the first part, then the others in order (split-K epilogue)
        r = g[0] + bias[c];
        for (int s = 1; s < S; ++s) r = r + g[s];
        C[i] = r;
        return;
    }
    if (comb == 4) {  // the bias into the last part, then the others from the first
        r = g[S - 1] + bias[c];
        for (int s = 0; s < S - 1; ++s) r = r + g[s];
        C[i] = r;
        return;
    }
    if (comb == 0) {
        for (int off = S / 2; off > 0; off /= 2)
            for (int s = 0; s < off; ++s) g[s] = g[s] + g[s + off];
        r = g[0];
    } else if (comb == 1) {
        r = g[0];
        for (int s = 1; s < S; ++s) r = r + g[s];
    } else {
        for (int w = 1; w < S; w *= 2)
            for (int s = 0; s + w < S; s += 2 * w) g[s] = g[s] + g[s + w];
        r = g[0];
    }
    C[i] = r + bias[c];
}
"""
hyp = torch.cuda._compile_kernel(SRC, "hyp")

with torch.no_grad():
    c1, c2, co = j.c1(h), j.c2(h), j.co(h)
    a1 = F.gelu(j.l1(nxt) + c1)
    a2 = F.gelu(j.l2(a1) + c2)
layers = {
    "context -> first (c1)": (h, j.c1.weight, j.c1.bias),
    "context -> output (co)": (h, j.co.weight, j.co.bias),
    "frame -> first (l1, masked)": (nxt, j.l1.weight * j.l1.mask, j.l1.bias),
    "first -> second (l2, masked)": (a1, j.l2.weight * j.l2.mask, j.l2.bias),
    "second -> output (out, masked)": (a2, j.out.weight * j.out.mask, j.out.bias),
}
rows = 256
for name, (X, W, b) in layers.items():
    with profile(activities=[ProfilerActivity.CUDA]) as prof, torch.no_grad():
        Y = F.linear(X, W, b)
        torch.cuda.synchronize()
    kern = [e.key[:60] for e in prof.key_averages() if e.self_device_time_total > 0]
    K, N = W.shape[1], W.shape[0]
    A, B, want = X[:rows].contiguous(), W.contiguous(), Y[:rows]
    best = []
    for S, v, fma, comb in itertools.product(
        (1, 2, 4, 8, 16, 32), (1, 2, 4, 8, 16, 32, 64, 128, 256, 512), (1, 0), (0, 1, 2, 3, 4)
    ):
        if S == 1 and comb:
            continue
        out = torch.empty(rows, N, device="cuda")
        hyp(
            grid=((rows * N + 127) // 128, 1, 1),
            block=(128, 1, 1),
            args=[A, B, b.contiguous(), out, rows, K, N, S, v, fma, comb],
        )
        torch.cuda.synchronize()
        best.append((int((out == want).sum()), (S, v, fma, comb)))
    best.sort(key=lambda x: -x[0])
    print(f"{name} ({M} x {K} -> {N}); kernels {kern}", flush=True)
    for same, hh in best[:3]:
        tag = "MATCH" if same == rows * N else "best "
        print(f"    {tag} {same}/{rows * N}: S, run, fma, combine = {hh}", flush=True)
