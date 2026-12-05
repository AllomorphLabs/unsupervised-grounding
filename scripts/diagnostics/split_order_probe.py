"""Probe (decision 32): in what order are the split step's column sums formed?

``latent_rows.loglik_rows`` still stores the responsibilities ``r`` (chunk x views) for two
reductions over rows: PyTorch's column sum ``r.sum(0)`` and the matrix product ``r.T @ zc``. If
our own kernel can form both in their own orders, ``r`` need never be stored. This compares, at a
real split step's sizes (2,048 x 23,183 responsibilities, 64 summary dimensions):

- ``r.sum(0)`` with a transcription of PyTorch's column sum for this shape (``Reduce.cuh``:
  16 warps per 32 columns, each warp taking every 16th row into 4 running sums in turn, combined
  in order, then a tree across the warps);
- ``r.T @ zc`` with families of orders over the 2,048 rows (as ``gemm_order_search.py``), and
  names the library kernel used.

GPU only; seconds.

    uv run python scripts/diagnostics/split_order_probe.py [rows] [views]
"""

import itertools
import sys

import torch
from torch.profiler import ProfilerActivity, profile

SRC = r"""
extern "C" __global__ void colsum(const float* __restrict__ r, float* __restrict__ out,
                                  int rows, int K) {
    __shared__ float sh[16][32];
    int lane = threadIdx.x, y = threadIdx.y;
    int k = blockIdx.x * 32 + lane;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (k < K) {
        int idx = y;
        while (idx + 3 * 16 < rows) {
            for (int i = 0; i < 4; ++i) acc[i] = acc[i] + r[(long)(idx + i * 16) * K + k];
            idx += 64;
        }
        for (int i = 0; i < 4 && idx < rows; ++i, idx += 16) acc[i] = acc[i] + r[(long)idx * K + k];
    }
    float v = ((acc[0] + acc[1]) + acc[2]) + acc[3];
    sh[y][lane] = v;
    for (int off = 8; off > 0; off >>= 1) {
        __syncthreads();
        if (y < off) {
            v = v + sh[y + off][lane];
            sh[y][lane] = v;
        }
    }
    if (y == 0 && k < K) out[k] = v;
}

extern "C" __global__ void hyp(const float* __restrict__ A, const float* __restrict__ B,
                               float* __restrict__ C, int M, int Kr, int N,
                               int S, int v, int fma, int comb) {
    // C[m, c] = sum over j of A[m, j] * B[c, j], terms dealt to S groups in runs of v.
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)M * N) return;
    int m = i / N, c = i % N;
    const float* a = A + (long)m * Kr;
    const float* b = B + (long)c * Kr;
    float g[256];
    for (int s = 0; s < S; ++s) g[s] = 0.0f;
    for (int j = 0; j < Kr; ++j) {
        int s = (j / v) % S;
        g[s] = fma ? fmaf(a[j], b[j], g[s]) : __fadd_rn(g[s], __fmul_rn(a[j], b[j]));
    }
    float r;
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
    C[i] = r;
}
"""
colsum = torch.cuda._compile_kernel(SRC, "colsum")
hyp = torch.cuda._compile_kernel(SRC, "hyp")
gen = torch.Generator(device="cuda").manual_seed(0)
rows = int(sys.argv[1]) if len(sys.argv) > 1 else 2048  # a chunk's rows (the last is shorter)
K, D = (int(sys.argv[2]) if len(sys.argv) > 2 else 23183), 64  # views (main grid: 122902)
t = torch.randn(rows, K, device="cuda", generator=gen) * 3
r = torch.softmax(t, 1)  # responsibilities: rows sum to 1
zc = torch.randn(rows, D, device="cuda", generator=gen)

ref = r.sum(0)
out = torch.empty(K, device="cuda")
colsum(grid=((K + 31) // 32, 1, 1), block=(32, 16, 1), args=[r, out, rows, K])
torch.cuda.synchronize()
print(f"column sum: {int((out == ref).sum())} of {K} columns identical", flush=True)

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    lib = r.T @ zc
    torch.cuda.synchronize()
names = [e.key[:80] for e in prof.key_averages() if e.self_device_time_total > 0]
print(f"r.T @ zc kernels: {names}", flush=True)
cols = 1024  # enough outputs to tell orders apart
A = r.T[:cols].contiguous()  # cols x rows
B = zc.T.contiguous()  # D x rows
want = lib[:cols]
found = []
for S, v, fma, comb in itertools.product(
    (1, 2, 4, 8, 16, 32, 64, 128, 256),
    (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024),
    (1, 0),
    (0, 1, 2),
):
    if S == 1 and comb:
        continue
    C = torch.empty(cols, D, device="cuda")
    hyp(
        grid=((cols * D + 127) // 128, 1, 1),
        block=(128, 1, 1),
        args=[A, B, C, cols, rows, D, S, v, fma, comb],
    )
    torch.cuda.synchronize()
    same = int((C == want).sum())
    found.append((same, (S, v, fma, comb)))
found.sort(key=lambda x: -x[0])
for same, h in found[:6]:
    print(
        f"  {'MATCH' if same == cols * D else 'best '} {same}/{cols * D}: "
        f"S, run, fma, combine = {h}",
        flush=True,
    )
