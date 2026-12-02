"""The joint frame sampler in GPU kernels that read only what they use (decision 32).

The plain sampler (``FrameModel._sample_eager``) draws a frame value by value. At each value it
computes a few new hidden units and one logit with three matrix products, and each product reads
every row's whole frame or hidden layer, although most weights there are exactly zero (the
network is masked). That is about 18 GB of reads per call at a grid search's size, and the
sampler is limited by them.

Here the frame and both hidden layers are kept in GPU memory column by column (one column per
value or unit, one entry per row), so that a warp of 32 rows reads one column in a single
transaction, and at each value three kernels, one thread per row, compute the new first-layer
units, the new second-layer units and the logit, reading only the columns whose weights are not
zero. Each sum is formed in the order the GPU's matrix library uses for the plain sampler's
products (``scripts/diagnostics/gemm_order_probe.py``, ``gemm_order_search.py``):

- first x second layer (``sgemm_32x32_sliced1x4``): 4 slices, terms dealt in runs of 8 (term ``k``
  to slice ``(k // 8) % 4``), each slice a running fused multiply-add sum, the slices combined as
  ``(s0 + s1) + (s2 + s3)``;
- second layer x output (``gemvx``): 8 lanes, term ``k`` to lane ``k % 8``, each a running fused
  multiply-add sum, combined by halving (lane ``i`` takes ``i + 4``, then ``i + 2``, then
  ``i + 1``);
- frame x first layer: ``P1`` (slices, run length, how they combine), from the order search.

A term whose weight or input is exactly zero adds exactly zero to its running sum, so it is
skipped. The element-wise parts are PyTorch's own formulas in its order. The random draws are made
by PyTorch, one ``torch.rand`` call per value as in the plain sampler. Rows whose frames won't be
used (the particles of finished episodes) are skipped, their draws still made. Every sample, and
every hidden unit, is meant to be the plain sampler's bit for bit (``sampler_kernel_exact.py``).
"""

from __future__ import annotations

import torch

THREADS = 128
# The first product's order: slices, run length and how the slices combine (0: in order,
# 1: neighbours first, as the second product, 2: halving). A plain running sum is (1, 1, 0).
P1 = (1, 1, 0)

SRC = r"""
__device__ __forceinline__ float gelu(float s) {
    return s * 0.5f * (1.0f + erff(s * 0.70710678118654752440f));
}
__device__ __forceinline__ float combine(float* p, int S, int how) {
    if (S == 1) return p[0];
    if (how == 0) { float r = p[0]; for (int i = 1; i < S; ++i) r = r + p[i]; return r; }
    if (how == 1) {
        for (int w = 1; w < S; w *= 2)
            for (int i = 0; i + w < S; i += 2 * w) p[i] = p[i] + p[i + w];
        return p[0];
    }
    for (int off = S / 2; off > 0; off /= 2)
        for (int i = 0; i < off; ++i) p[i] = p[i] + p[i + off];
    return p[0];
}

// New first-layer units at value v: one thread per row.
extern "C" __global__ void layer1(const float* __restrict__ XT, const float* __restrict__ W1,
                                  const float* __restrict__ B1, const float* __restrict__ C1T,
                                  const int* __restrict__ G1, const int* __restrict__ LIVE,
                                  float* __restrict__ A1T, int n, int D, int v,
                                  int S, int RUN, int HOW, int use_live) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || (use_live && !LIVE[row])) return;
    const int* g = G1 + v * 8;
    int nu = 0;
    while (nu < 8 && g[nu] >= 0) ++nu;
    if (nu == 0) return;
    float acc[8][8];
    for (int q = 0; q < nu; ++q) for (int s = 0; s < S; ++s) acc[q][s] = 0.0f;
    for (int k = 0; k < v; ++k) {
        float xv = XT[(long)k * n + row];
        if (xv == 0.0f) continue;
        int s = (k / RUN) % S;
        for (int q = 0; q < nu; ++q) acc[q][s] = fmaf(xv, W1[(long)g[q] * D + k], acc[q][s]);
    }
    for (int q = 0; q < nu; ++q) {
        int u = g[q];
        float m = combine(acc[q], S, HOW);
        A1T[(long)u * n + row] = gelu((m + B1[u]) + C1T[(long)u * n + row]);
    }
}

// New second-layer units at value v: 4 slices in runs of 8, combined neighbours first.
extern "C" __global__ void layer2(const float* __restrict__ A1T, const float* __restrict__ W2,
                                  const float* __restrict__ B2, const float* __restrict__ C2T,
                                  const int* __restrict__ G2,
                                  const unsigned char* __restrict__ NZ2,
                                  const int* __restrict__ LIVE, float* __restrict__ A2T,
                                  int n, int H, int v, int use_live) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || (use_live && !LIVE[row])) return;
    const int* g = G2 + v * 8;
    int nu = 0;
    while (nu < 8 && g[nu] >= 0) ++nu;
    if (nu == 0) return;
    float acc[8][4];
    for (int q = 0; q < nu; ++q) for (int s = 0; s < 4; ++s) acc[q][s] = 0.0f;
    const unsigned char* nz = NZ2 + (long)v * H;
    for (int k = 0; k < H; ++k) {
        if (!nz[k]) continue;
        float a = A1T[(long)k * n + row];
        int s = (k >> 3) & 3;
        for (int q = 0; q < nu; ++q) {
            float w = W2[(long)g[q] * H + k];
            if (w != 0.0f) acc[q][s] = fmaf(a, w, acc[q][s]);
        }
    }
    for (int q = 0; q < nu; ++q) {
        int u = g[q];
        float m = (acc[q][0] + acc[q][1]) + (acc[q][2] + acc[q][3]);
        A2T[(long)u * n + row] = gelu((m + B2[u]) + C2T[(long)u * n + row]);
    }
}

// The logit at value v and its draw: 8 lanes, combined by halving.
extern "C" __global__ void out_draw(const float* __restrict__ A2T, const float* __restrict__ WO,
                                    const float* __restrict__ BO, const float* __restrict__ COT,
                                    const float* __restrict__ U, const int* __restrict__ LIVE,
                                    float* __restrict__ XT, int n, int H, int v, int use_live) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    if (use_live && !LIVE[row]) { XT[(long)v * n + row] = 0.0f; return; }
    const float* w = WO + (long)v * H;
    float p[8];
    for (int i = 0; i < 8; ++i) p[i] = 0.0f;
    for (int k = 0; k < H; ++k) {
        float wk = w[k];
        if (wk != 0.0f) p[k & 7] = fmaf(A2T[(long)k * n + row], wk, p[k & 7]);
    }
    float g0 = p[0] + p[4], g1 = p[1] + p[5], g2 = p[2] + p[6], g3 = p[3] + p[7];
    g0 = g0 + g2;
    g1 = g1 + g3;
    float l = ((g0 + g1) + BO[v]) + COT[(long)v * n + row];
    float u = U[(long)v * n + row];
    XT[(long)v * n + row] = u < 1.0f / (1.0f + expf(-l)) ? 1.0f : 0.0f;
}
"""

_KERNEL: dict = {}


def _kernel() -> dict:
    """The three kernels, compiled on first use (before any CUDA graph records)."""
    if not _KERNEL:
        for name in ("layer1", "layer2", "out_draw"):
            _KERNEL[name] = torch.cuda._compile_kernel(SRC, name, nvcc_options=["--fmad=false"])
    return _KERNEL


def kernel_plan(fm) -> dict:
    """The masked weights, the units first computed at each value, and which first-layer columns
    any of a value's new second-layer units reads; kept while the weights are unchanged."""
    j = fm.joint
    version = tuple(p._version for p in (j.l1.weight, j.l1.bias, j.l2.weight, j.l2.bias))
    version += (j.out.weight._version, j.out.bias._version, j.l1.weight.device)
    cached = getattr(fm, "_kplan", None)
    if cached is not None and cached[0] == version:
        return cached[1]
    plan, wo = fm._sample_plan()
    d, H = fm.frame_size, j.l1.weight.shape[0]
    G1 = torch.full((d, 8), -1, dtype=torch.int32)
    G2 = torch.full((d, 8), -1, dtype=torch.int32)
    W2 = (j.l2.weight * j.l2.mask).contiguous()
    NZ2 = torch.zeros(d, H, dtype=torch.uint8)
    for v in range(d):
        g1, _, _, g2, _, _ = plan[v]
        for G, g in ((G1, g1), (G2, g2)):
            if g is not None:
                if len(g) > 8:
                    raise ValueError("more than 8 new units at one value")
                G[v, : len(g)] = g.cpu().int()
        if g2 is not None:
            NZ2[v] = (W2[g2] != 0).any(0).cpu().to(torch.uint8)
    dev = j.l1.weight.device
    kp = {
        "W1": (j.l1.weight * j.l1.mask).contiguous(),
        "B1": j.l1.bias.contiguous(),
        "W2": W2,
        "B2": j.l2.bias.contiguous(),
        "WO": wo.contiguous(),
        "BO": j.out.bias.contiguous(),
        "G1": G1.to(dev),
        "G2": G2.to(dev),
        "NZ2": NZ2.to(dev),
    }
    fm._kplan = (version, kp)
    return kp


@torch.no_grad()
def sample_kernel(fm, h: torch.Tensor, generator, repeat: int = 1, debug: bool = False, live=None):
    """``fm.sample_next(h, generator, repeat)`` computed by the kernels. With ``debug``, also the
    final hidden units of both layers (rows x units), for checking.

    ``live``: per context, whether its sampled frames will be used. Rows whose frames won't be
    are skipped and return zeros. Every random draw is still made, so the used rows' samples,
    and every later draw, are unchanged."""
    k = _kernel()
    kp = kernel_plan(fm)
    c1, c2, co = fm._contexts(h, repeat)
    n, d, H = c1.shape[0], fm.frame_size, c1.shape[1]
    C1T, C2T, COT = c1.T.contiguous(), c2.T.contiguous(), co.T.contiguous()
    U = torch.empty(d, n, device=h.device)
    for v in range(d):  # one call per value, as the plain sampler draws
        U[v] = torch.rand(n, device=h.device, generator=generator)
    XT = torch.zeros(d, n, device=h.device)
    A1T = torch.zeros(H, n, device=h.device)
    A2T = torch.zeros(H, n, device=h.device)
    if live is None:
        L, use = kp["G1"], 0  # any int tensor: unread
    else:
        L, use = live.to(torch.int32).repeat_interleave(repeat, 0).contiguous(), 1
    s1, run1, how1 = P1
    grid, block = ((n + THREADS - 1) // THREADS, 1, 1), (THREADS, 1, 1)
    for v in range(d):
        k["layer1"](
            grid=grid,
            block=block,
            args=[XT, kp["W1"], kp["B1"], C1T, kp["G1"], L, A1T, n, d, v, s1, run1, how1, use],
        )
        k["layer2"](
            grid=grid,
            block=block,
            args=[A1T, kp["W2"], kp["B2"], C2T, kp["G2"], kp["NZ2"], L, A2T, n, H, v, use],
        )
        k["out_draw"](
            grid=grid,
            block=block,
            args=[A2T, kp["WO"], kp["BO"], COT, U, L, XT, n, H, v, use],
        )
    X = XT.T.contiguous()
    return (X, A1T.T.contiguous(), A2T.T.contiguous()) if debug else X
