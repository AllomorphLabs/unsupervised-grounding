"""The joint frame sampler as one GPU kernel that reads only what it uses (decision 32).

The plain sampler (``FrameModel._sample_eager``) draws a frame value by value. At each value it
computes a few new hidden units and one logit with three matrix products, and each product reads
every row's whole frame or hidden layer, although only a few columns are new and most weights are
exactly zero (the network is masked). That is about 18 GB of reads per call at a grid search's
size, and the sampler is limited by them.

Here each block of threads takes a few rows and keeps their frame and hidden units in on-chip
shared memory for all values. Each new unit and logit is summed in the order the GPU's matrix
library uses for the plain sampler's products, found by ``scripts/diagnostics/gemm_order_probe.py``
and ``gemm_order_search.py``:

- frame x first layer: one running sum in index order;
- first x second layer (``sgemm_32x32_sliced1x4``): 4 slices, terms dealt in runs of 8 (term ``k``
  to slice ``(k // 8) % 4``), each slice a running fused multiply-add sum, the slices combined as
  ``(s0 + s1) + (s2 + s3)``;
- second layer x output (``gemvx``): 8 lanes, term ``k`` to lane ``k % 8``, each a running fused
  multiply-add sum, combined by halving (lane ``i`` takes ``i + 4``, then ``i + 2``, then
  ``i + 1``).

A term whose weight or input is exactly zero adds exactly zero to its running sum, so it is
skipped. The element-wise parts are PyTorch's own formulas in its order, as in the fused sampler.
The random draws are made by PyTorch, one ``torch.rand`` call per value as in the plain sampler,
so the same generator gives the same draws. Every sample is meant to be the plain sampler's bit for
bit; ``scripts/diagnostics/sampler_kernel_exact.py`` checks it.
"""

from __future__ import annotations

import torch

ROWS = 4  # rows per block: their frame and hidden units fit in 48 KB of shared memory
THREADS = 128

SRC = r"""
#define ROWS 4
#define HMAX 1024
#define DMAX 256
#define GMAX 8
extern "C" __global__ void sample_frames(
    const float* __restrict__ W1, const float* __restrict__ B1,   // H x D (masked), H
    const float* __restrict__ W2, const float* __restrict__ B2,   // H x H (masked), H
    const float* __restrict__ WO, const float* __restrict__ BO,   // D x H (masked), D
    const float* __restrict__ C1, const float* __restrict__ C2,   // n x H each
    const float* __restrict__ CO,                                 // n x D
    const float* __restrict__ U,                                  // D x n random draws
    const int* __restrict__ G1, const int* __restrict__ G2,       // D x GMAX unit lists, -1 pad
    const int* __restrict__ LIVE,                                 // n: 0 = row's frame unused
    float* __restrict__ X, float* __restrict__ A1out, float* __restrict__ A2out,
    int n, int D, int H, int debug, int use_live)
{
    __shared__ float x[ROWS][DMAX];
    __shared__ float a1[ROWS][HMAX];
    __shared__ float a2[ROWS][HMAX];
    __shared__ float part[ROWS][GMAX][8];
    int row0 = blockIdx.x * ROWS;
    int tid = threadIdx.x;
    if (use_live) {
        // A block whose rows are all unused writes zeros and stops; its draws were made anyway.
        bool any = false;
        for (int r = 0; r < ROWS; ++r) any |= (row0 + r < n) && LIVE[row0 + r];
        if (!any) {
            for (int i = tid; i < ROWS * D; i += blockDim.x) {
                int row = row0 + i / D;
                if (row < n) X[(long)row * D + i % D] = 0.0f;
            }
            return;
        }
    }
    for (int i = tid; i < ROWS * DMAX; i += blockDim.x) x[i / DMAX][i % DMAX] = 0.0f;
    for (int i = tid; i < ROWS * HMAX; i += blockDim.x) {
        a1[i / HMAX][i % HMAX] = 0.0f;
        a2[i / HMAX][i % HMAX] = 0.0f;
    }
    __syncthreads();
    for (int v = 0; v < D; ++v) {
        const int* g1 = G1 + v * GMAX;
        const int* g2 = G2 + v * GMAX;
        // First layer: one running sum over the frame values in order; only values equal to 1
        // add anything (the frame is 0 or 1, and adding 0 is exact).
        if (tid < ROWS * GMAX) {
            int r = tid / GMAX, q = tid % GMAX, u = g1[q];
            int row = row0 + r;
            if (u >= 0 && row < n) {
                const float* w = W1 + (long)u * D;
                float acc = 0.0f;
                for (int k = 0; k < v; ++k)
                    if (x[r][k] != 0.0f) acc = fmaf(x[r][k], w[k], acc);
                float s = (acc + B1[u]) + C1[(long)row * H + u];
                a1[r][u] = s * 0.5f * (1.0f + erff(s * 0.70710678118654752440f));
            }
        }
        __syncthreads();
        // Second layer: 4 slices in runs of 8, each a running fused multiply-add sum.
        if (tid < ROWS * GMAX * 4) {
            int r = tid / (GMAX * 4), q = (tid / 4) % GMAX, sl = tid % 4, u = g2[q];
            if (u >= 0 && row0 + r < n) {
                const float* w = W2 + (long)u * H;
                float acc = 0.0f;
                for (int base = sl * 8; base < H; base += 32)
                    for (int k = base; k < base + 8 && k < H; ++k) {
                        float wk = w[k];
                        if (wk != 0.0f) acc = fmaf(a1[r][k], wk, acc);
                    }
                part[r][q][sl] = acc;
            }
        }
        __syncthreads();
        if (tid < ROWS * GMAX) {
            int r = tid / GMAX, q = tid % GMAX, u = g2[q];
            int row = row0 + r;
            if (u >= 0 && row < n) {
                float m = (part[r][q][0] + part[r][q][1]) + (part[r][q][2] + part[r][q][3]);
                float s = (m + B2[u]) + C2[(long)row * H + u];
                a2[r][u] = s * 0.5f * (1.0f + erff(s * 0.70710678118654752440f));
            }
        }
        __syncthreads();
        // Output: 8 lanes, term k to lane k % 8, combined by halving.
        if (tid < ROWS * 8) {
            int r = tid / 8, ln = tid % 8;
            if (row0 + r < n) {
                const float* w = WO + (long)v * H;
                float acc = 0.0f;
                for (int k = ln; k < H; k += 8) {
                    float wk = w[k];
                    if (wk != 0.0f) acc = fmaf(a2[r][k], wk, acc);
                }
                part[r][0][ln] = acc;
            }
        }
        __syncthreads();
        if (tid < ROWS) {
            int r = tid, row = row0 + r;
            if (row < n) {
                float* p = part[r][0];
                float g0 = p[0] + p[4], g1v = p[1] + p[5], g2v = p[2] + p[6], g3 = p[3] + p[7];
                g0 = g0 + g2v;
                g1v = g1v + g3;
                float m = g0 + g1v;
                float l = (m + BO[v]) + CO[(long)row * D + v];
                float u = U[(long)v * n + row];
                float val = u < 1.0f / (1.0f + expf(-l)) ? 1.0f : 0.0f;
                x[r][v] = val;
                X[(long)row * D + v] = val;
            }
        }
        __syncthreads();
    }
    if (debug) {
        for (int i = tid; i < ROWS * H; i += blockDim.x) {
            int r = i / H, k = i % H, row = row0 + r;
            if (row < n) {
                A1out[(long)row * H + k] = a1[r][k];
                A2out[(long)row * H + k] = a2[r][k];
            }
        }
    }
}
"""

_KERNEL: dict = {}


def _kernel():
    if "k" not in _KERNEL:
        _KERNEL["k"] = torch.cuda._compile_kernel(
            SRC, "sample_frames", nvcc_options=["--fmad=false"]
        )
    return _KERNEL["k"]


def kernel_plan(fm) -> dict:
    """The masked weights and, for each value, the units first computed there, kept while the
    weights are unchanged."""
    j = fm.joint
    version = tuple(p._version for p in (j.l1.weight, j.l1.bias, j.l2.weight, j.l2.bias))
    version += (j.out.weight._version, j.out.bias._version, j.l1.weight.device)
    cached = getattr(fm, "_kplan", None)
    if cached is not None and cached[0] == version:
        return cached[1]
    plan, wo = fm._sample_plan()
    d, H = fm.frame_size, j.l1.weight.shape[0]
    if d > 256 or H > 1024:
        raise ValueError("the sampler kernel holds at most 256 values and 1024 hidden units")
    G1 = torch.full((d, 8), -1, dtype=torch.int32)
    G2 = torch.full((d, 8), -1, dtype=torch.int32)
    for v in range(d):
        g1, _, _, g2, _, _ = plan[v]
        for G, g in ((G1, g1), (G2, g2)):
            if g is not None:
                if len(g) > 8:
                    raise ValueError("more than 8 new units at one value")
                G[v, : len(g)] = g.cpu().int()
    dev = j.l1.weight.device
    kp = {
        "W1": (j.l1.weight * j.l1.mask).contiguous(),
        "B1": j.l1.bias.contiguous(),
        "W2": (j.l2.weight * j.l2.mask).contiguous(),
        "B2": j.l2.bias.contiguous(),
        "WO": wo.contiguous(),
        "BO": j.out.bias.contiguous(),
        "G1": G1.to(dev),
        "G2": G2.to(dev),
    }
    fm._kplan = (version, kp)
    return kp


@torch.no_grad()
def sample_kernel(fm, h: torch.Tensor, generator, repeat: int = 1, debug: bool = False, live=None):
    """``fm.sample_next(h, generator, repeat)`` computed by the kernel. With ``debug``, also the
    final hidden units of both layers, for checking.

    ``live``: per context, whether its sampled frames will be used. Blocks of rows none of whose
    frames will be used are skipped and return zeros. Every random draw is still made, so the
    used rows' samples, and every later draw, are unchanged."""
    kp = kernel_plan(fm)
    c1, c2, co = (c.contiguous() for c in fm._contexts(h, repeat))
    n, d, H = c1.shape[0], fm.frame_size, c1.shape[1]
    U = torch.empty(d, n, device=h.device)
    for v in range(d):  # one call per value, as the plain sampler draws
        U[v] = torch.rand(n, device=h.device, generator=generator)
    X = torch.empty(n, d, device=h.device)
    if live is None:
        L, use_live = kp["G1"], 0  # any int tensor: unread
    else:
        L, use_live = live.to(torch.int32).repeat_interleave(repeat, 0).contiguous(), 1
    A1 = torch.empty(n, H, device=h.device) if debug else X
    A2 = torch.empty(n, H, device=h.device) if debug else X
    _kernel()(
        grid=((n + ROWS - 1) // ROWS, 1, 1),
        block=(THREADS, 1, 1),
        args=[
            kp["W1"],
            kp["B1"],
            kp["W2"],
            kp["B2"],
            kp["WO"],
            kp["BO"],
            c1,
            c2,
            co,
            U,
            kp["G1"],
            kp["G2"],
            L,
            X,
            A1,
            A2,
            n,
            d,
            H,
            int(debug),
            use_live,
        ],
    )
    return (X, A1, A2) if debug else X
