"""Probe (decision 32): in what order does the GPU's matrix library add the products in the frame
sampler's three matrix products?

A float32 sum doesn't change when a term that is exactly zero is skipped (the product is exactly
zero, and adding zero is exact). The sampler's products are mostly such terms: at each value only
the hidden units already computed have nonzero weights. So a kernel of our own that reads only
those units gives bit for bit the library's result, *if* it adds the remaining terms in the
library's order. This finds that order for the real shapes.

From a tuning pair's joint frame model, runs the plain sampler for 8,192 rows up to a middle
value, then for each of its products (frame x first layer, first x second layer, second layer x
output) compares the library's result with our own kernels' under several orders:

- ``seq``: one running sum per output, the terms in index order, each added by a fused
  multiply-add; ``seq_nofma``: the same with separate multiply and add;
- ``split<c>``: the terms in chunks of ``c``, each chunk a running sum as ``seq``, the chunk sums
  then added in order (``split<c>s``) or pairwise (``split<c>t``);
- ``warp<s>``: 32 lanes, lane ``l`` summing terms ``l, l + 32, ...`` (``s`` = 1) or in runs of 4
  (``s`` = 4), then combined across lanes by a butterfly (offsets 16, 8, 4, 2, 1).

Also lists the library kernels that ran. Prints, per product and order, how many outputs match bit
for bit. GPU only; takes seconds.

    uv run python scripts/diagnostics/gemm_order_probe.py [pair]
"""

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
d = fm.frame_size
n = 8192
gen = torch.Generator(device="cuda").manual_seed(0)
h = torch.randn(n, fm.embed.weight.shape[0], device="cuda", generator=gen)

# -- run the plain sampler up to a middle value, keeping its state ----------------------------
plan, wo = fm._sample_plan()
stop = d // 2
with torch.no_grad():
    x = torch.zeros(n, d, device="cuda")
    c1, c2, co = j.c1(h), j.c2(h), j.co(h)
    a1 = torch.zeros(n, j.l1.weight.shape[0], device="cuda")
    a2 = torch.zeros(n, j.l2.weight.shape[0], device="cuda")
    for v in range(stop):
        g1, w1g, b1g, g2, w2g, b2g = plan[v]
        if g1 is not None:
            a1[:, g1] = F.gelu(x @ w1g.T + b1g + c1[:, g1])
        if g2 is not None:
            a2[:, g2] = F.gelu(a1 @ w2g.T + b2g + c2[:, g2])
        logit = a2 @ wo[v] + j.out.bias[v] + co[:, v]
        x[:, v] = (torch.rand(n, device="cuda", generator=gen) < torch.sigmoid(logit)).float()
    v = next(u for u in range(stop, d) if plan[u][0] is not None and plan[u][3] is not None)
    g1, w1g, b1g, g2, w2g, b2g = plan[v]
    products = {
        "frame x first layer (x @ w1g.T)": (x, w1g),
        "first x second layer (a1 @ w2g.T)": (a1, w2g),
        "second layer x output (a2 @ wo[v])": (a2, wo[v][None]),
    }
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        lib = {
            "frame x first layer (x @ w1g.T)": x @ w1g.T,
            "first x second layer (a1 @ w2g.T)": a1 @ w2g.T,
            "second layer x output (a2 @ wo[v])": (a2 @ wo[v])[:, None],
        }
        torch.cuda.synchronize()
print(f"value {v}; library kernels:")
for e in prof.key_averages():
    if getattr(e, "self_device_time_total", 0) > 0:
        print(f"  {e.key[:110]}  x{e.count}")

SRC = r"""
extern "C" __global__ void probe(const float* A, const float* B, float* C, int M, int K, int N,
                                 int mode, int chunk) {
    // A: M x K, B: N x K (each output's weights), C: M x N; one thread per output.
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)M * N) return;
    int m = i / N, c = i % N;
    const float* a = A + (long)m * K;
    const float* b = B + (long)c * K;
    float acc = 0.0f;
    if (mode == 0) {                       // seq: fused multiply-add in index order
        for (int k = 0; k < K; ++k) acc = fmaf(a[k], b[k], acc);
    } else if (mode == 1) {                // seq_nofma
        for (int k = 0; k < K; ++k) acc = __fadd_rn(acc, __fmul_rn(a[k], b[k]));
    } else if (mode == 2 || mode == 3) {   // split: chunk sums, then in order or pairwise
        float part[64];
        int nc = (K + chunk - 1) / chunk;
        for (int q = 0; q < nc; ++q) {
            float s = 0.0f;
            for (int k = q * chunk; k < min(K, (q + 1) * chunk); ++k) s = fmaf(a[k], b[k], s);
            part[q] = s;
        }
        if (mode == 2) { for (int q = 0; q < nc; ++q) acc = acc + part[q]; }
        else {
            for (int w = 1; w < nc; w *= 2)
                for (int q = 0; q + w < nc; q += 2 * w) part[q] = part[q] + part[q + w];
            acc = part[0];
        }
    } else {                               // warp: 32 lanes, then a butterfly
        float lane[32];
        int run = mode == 4 ? 1 : 4;
        for (int l = 0; l < 32; ++l) {
            float s = 0.0f;
            for (int base = l * run; base < K; base += 32 * run)
                for (int r = 0; r < run && base + r < K; ++r) s = fmaf(a[base + r], b[base + r], s);
            lane[l] = s;
        }
        for (int off = 16; off >= 1; off /= 2) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = lane[l] + lane[l ^ off];
            for (int l = 0; l < 32; ++l) lane[l] = nxt[l];
        }
        acc = lane[0];
    }
    C[i] = acc;
}
"""
kernel = torch.cuda._compile_kernel(SRC, "probe")
ORDERS = [("seq", 0, 0), ("seq_nofma", 1, 0)]
ORDERS += [(f"split{c}s", 2, c) for c in (16, 32, 64, 128, 256)]
ORDERS += [(f"split{c}t", 3, c) for c in (16, 32, 64, 128, 256)]
ORDERS += [("warp1", 4, 0), ("warp4", 5, 0)]

for name, (A, B) in products.items():
    A, B = A.contiguous(), B.contiguous()
    M, K = A.shape
    N = B.shape[0]
    ref = lib[name]
    print(f"\n{name}: {M} x {K} times {K} x {N}")
    for label, mode, chunk in ORDERS:
        if chunk and (K + chunk - 1) // chunk > 64:
            continue
        out = torch.empty(M, N, device="cuda")
        blocks = (M * N + 255) // 256
        kernel(grid=(blocks, 1, 1), block=(256, 1, 1), args=[A, B, out, M, K, N, mode, chunk])
        torch.cuda.synchronize()
        same = int((out == ref).sum())
        print(f"  {label:10s} {same:6d} of {M * N} outputs identical")
