"""The joint frame sampler as one GPU kernel with each row's units kept on chip (decision 32).

Version 3 (``sampler_kernel``) keeps the frame and hidden units in GPU memory and, at every
value, rereads every unit computed so far for every row: about 8 GB of reads per call, its
floor. Here each block of 128 threads owns 4 rows for the whole frame, holding their frame and
both hidden layers in shared memory (about 37 KB, so two blocks fit on each multiprocessor), and
works through the values in order. Only weights come from GPU memory, through the read-only cache
that every block shares.

At each value, three phases, separated by barriers, form each sum split across threads exactly
as the GPU's matrix library splits it for the plain sampler's products (see ``sampler_kernel``):

1. frame x first layer: per row, new unit and chunk (values 0-127, 128 onwards), a running fused
   multiply-add sum; the two chunk sums added;
2. first x second layer: per row, new unit and slice (terms dealt to 4 slices in runs of 8), a
   running fused multiply-add sum over that slice's terms with non-zero weights, in index order;
   combined as ``(s0 + s1) + (s2 + s3)``;
3. second layer x output: per row and lane (term ``k`` to lane ``k % 8``), likewise; combined by
   halving; then the draw.

The terms with non-zero weights form a few contiguous ranges of units at each value (the network's
masks give unit k a degree of k mod the frame size), listed once per model; each thread walks them
directly, with unit-stride reads and no index loads, the same for every thread. A term with a
zero weight or a zero frame value adds exactly zero, so leaving it out changes nothing. Every
sample and hidden unit is meant to be the plain sampler's bit for bit
(``scripts/diagnostics/sampler_kernel_exact.py``).
"""

from __future__ import annotations

import torch

ROWS = 4
THREADS = 128

SRC = r"""
#define ROWS 4
#define HMAX 1024
#define DMAX 256
#define GMAX 8
__device__ __forceinline__ float gelu(float s) {
    return s * 0.5f * (1.0f + erff(s * 0.70710678118654752440f));
}
extern "C" __global__ void sample4(
    const float* __restrict__ W1, const float* __restrict__ B1,   // H x D (masked), H
    const float* __restrict__ W2, const float* __restrict__ B2,   // H x H (masked), H
    const float* __restrict__ WO, const float* __restrict__ BO,   // D x H (masked), D
    const float* __restrict__ C1, const float* __restrict__ C2,   // n x H each
    const float* __restrict__ CO,                                 // n x D
    const float* __restrict__ U,                                  // D x n random draws
    const int* __restrict__ G1, const int* __restrict__ G2,       // D x GMAX new units, -1 pad
    const int* __restrict__ I2, const int* __restrict__ O2,       // ranges of non-zero terms:
    const int* __restrict__ I3, const int* __restrict__ O3,       // value v's are I[2i], I[2i+1]
                                                                  // for O[v] <= i < O[v + 1]
    const int* __restrict__ LIVE,
    float* __restrict__ X, float* __restrict__ A1out, float* __restrict__ A2out,
    int n, int D, int H, int debug, int use_live)
{
    __shared__ float x[ROWS][DMAX];
    __shared__ float a1[ROWS][HMAX];
    __shared__ float a2[ROWS][HMAX];
    __shared__ float p1[ROWS][GMAX][2];
    __shared__ float p2[ROWS][GMAX][4];
    __shared__ float p3[ROWS][8];
    __shared__ int live[ROWS];
    const int row0 = blockIdx.x * ROWS;
    const int tid = threadIdx.x;
    if (tid < ROWS) live[tid] = (row0 + tid < n) && (!use_live || LIVE[row0 + tid]);
    for (int i = tid; i < ROWS * DMAX; i += blockDim.x) x[i / DMAX][i % DMAX] = 0.0f;
    for (int i = tid; i < ROWS * HMAX; i += blockDim.x) {
        a1[i / HMAX][i % HMAX] = 0.0f;
        a2[i / HMAX][i % HMAX] = 0.0f;
    }
    __syncthreads();
    bool any = false;
    for (int r = 0; r < ROWS; ++r) any |= live[r] != 0;
    if (!any) {  // every row's frame unused: zeros, and stop (the draws were made anyway)
        for (int i = tid; i < ROWS * D; i += blockDim.x) {
            int row = row0 + i / D;
            if (row < n) X[(long)row * D + i % D] = 0.0f;
        }
        return;
    }
    for (int v = 0; v < D; ++v) {
        const int* g1 = G1 + v * GMAX;
        const int* g2 = G2 + v * GMAX;
        // 1. first layer: thread (row, unit, chunk)
        {
            int r = tid / (GMAX * 2), q = (tid / 2) % GMAX, c = tid % 2;
            int u = g1[q];
            if (r < ROWS && u >= 0 && live[r]) {
                const float* w = W1 + (long)u * D;
                int k0 = c ? 128 : 0, k1 = c ? v : min(v, 128);
                float acc = 0.0f;
                for (int k = k0; k < k1; ++k) {
                    float xv = x[r][k];
                    if (xv != 0.0f) acc = fmaf(xv, __ldg(w + k), acc);
                }
                p1[r][q][c] = acc;
            }
        }
        __syncthreads();
        if (tid < ROWS * GMAX) {
            int r = tid / GMAX, q = tid % GMAX, u = g1[q];
            if (u >= 0 && live[r]) {
                float m = p1[r][q][0] + p1[r][q][1];
                a1[r][u] = gelu((m + B1[u]) + C1[(long)(row0 + r) * H + u]);
            }
        }
        __syncthreads();
        // 2. second layer: thread (row, unit, slice)
        {
            int r = tid / (GMAX * 4), q = (tid / 4) % GMAX, s = tid % 4;
            int u = g2[q];
            if (r < ROWS && u >= 0 && live[r]) {
                const float* w = W2 + (long)u * H;
                float acc = 0.0f;
                for (int iv = O2[v]; iv < O2[v + 1]; ++iv) {
                    int a = I2[2 * iv], z = I2[2 * iv + 1];
                    int run = a >> 3;
                    run += (s - (run & 3) + 4) & 3;  // this slice's first run of 8 in the range
                    for (; run * 8 < z; run += 4) {
                        int k0 = max(a, run * 8), k1 = min(z, run * 8 + 8);
                        #pragma unroll
                        for (int k = k0; k < k1; ++k) acc = fmaf(a1[r][k], __ldg(w + k), acc);
                    }
                }
                p2[r][q][s] = acc;
            }
        }
        __syncthreads();
        if (tid < ROWS * GMAX) {
            int r = tid / GMAX, q = tid % GMAX, u = g2[q];
            if (u >= 0 && live[r]) {
                float m = (p2[r][q][0] + p2[r][q][1]) + (p2[r][q][2] + p2[r][q][3]);
                a2[r][u] = gelu((m + B2[u]) + C2[(long)(row0 + r) * H + u]);
            }
        }
        __syncthreads();
        // 3. output: thread (row, lane)
        if (tid < ROWS * 8) {
            int r = tid / 8, l = tid % 8;
            if (live[r]) {
                const float* w = WO + (long)v * H;
                float acc = 0.0f;
                for (int iv = O3[v]; iv < O3[v + 1]; ++iv) {
                    int a = I3[2 * iv], z = I3[2 * iv + 1];
                    #pragma unroll 4
                    for (int k = a + ((l - a % 8) + 8) % 8; k < z; k += 8)
                        acc = fmaf(a2[r][k], __ldg(w + k), acc);
                }
                p3[r][l] = acc;
            }
        }
        __syncthreads();
        if (tid < ROWS) {
            int r = tid, row = row0 + r;
            if (row < n) {
                float val = 0.0f;
                if (live[r]) {
                    float* p = p3[r];
                    float g0 = p[0] + p[4], gg1 = p[1] + p[5], gg2 = p[2] + p[6], g3 = p[3] + p[7];
                    g0 = g0 + gg2;
                    gg1 = gg1 + g3;
                    float l = ((g0 + gg1) + BO[v]) + CO[(long)row * D + v];
                    float uu = U[(long)v * n + row];
                    val = uu < 1.0f / (1.0f + expf(-l)) ? 1.0f : 0.0f;
                }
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
        _KERNEL["k"] = torch.cuda._compile_kernel(SRC, "sample4", nvcc_options=["--fmad=false"])
    return _KERNEL["k"]


def _ranges(mask: torch.Tensor) -> list[int]:
    """The runs of True in ``mask`` as flat [start, end) pairs, in order."""
    out, start = [], None
    for k, on in enumerate(mask.tolist()):
        if on and start is None:
            start = k
        elif not on and start is not None:
            out += [start, k]
            start = None
    if start is not None:
        out += [start, len(mask)]
    return out


def kernel_plan(fm) -> dict:
    """Masked weights, each value's new units, and the ranges of terms with non-zero weights (the
    second product's per value, over its new units; the third's per value); kept while the
    weights are unchanged."""
    j = fm.joint
    version = tuple(p._version for p in (j.l1.weight, j.l1.bias, j.l2.weight, j.l2.bias))
    version += (j.out.weight._version, j.out.bias._version, j.l1.weight.device)
    cached = getattr(fm, "_kplan4", None)
    if cached is not None and cached[0] == version:
        return cached[1]
    plan, wo = fm._sample_plan()
    d, H = fm.frame_size, j.l1.weight.shape[0]
    if d > 256 or H > 1024:
        raise ValueError("the kernel holds at most 256 values and 1024 hidden units")
    W2 = (j.l2.weight * j.l2.mask).contiguous()
    G1 = torch.full((d, 8), -1, dtype=torch.int32)
    G2 = torch.full((d, 8), -1, dtype=torch.int32)
    I2, O2, I3, O3 = [], [0], [], [0]
    W2c, WOc = W2.cpu(), wo.cpu()
    for v in range(d):
        g1, _, _, g2, _, _ = plan[v]
        for G, g in ((G1, g1), (G2, g2)):
            if g is not None:
                if len(g) > 8:
                    raise ValueError("more than 8 new units at one value")
                G[v, : len(g)] = g.cpu().int()
        nz = (W2c[g2.cpu()] != 0).any(0) if g2 is not None else torch.zeros(H, dtype=torch.bool)
        for starts, offsets, mask in ((I2, O2, nz), (I3, O3, WOc[v] != 0)):
            starts += _ranges(mask)
            offsets.append(len(starts) // 2)
    dev = j.l1.weight.device

    def ints(a):
        return torch.tensor(a, dtype=torch.int32, device=dev)

    kp = {
        "W1": (j.l1.weight * j.l1.mask).contiguous(),
        "B1": j.l1.bias.contiguous(),
        "W2": W2,
        "B2": j.l2.bias.contiguous(),
        "WO": wo.contiguous(),
        "BO": j.out.bias.contiguous(),
        "G1": G1.to(dev),
        "G2": G2.to(dev),
        "I2": ints(I2),
        "O2": ints(O2),
        "I3": ints(I3),
        "O3": ints(O3),
    }
    fm._kplan4 = (version, kp)
    return kp


@torch.no_grad()
def sample_kernel(fm, h: torch.Tensor, generator, repeat: int = 1, debug: bool = False, live=None):
    """``fm.sample_next(h, generator, repeat)`` computed by the kernel (as version 3's, with the
    same arguments and results)."""
    k = _kernel()
    kp = kernel_plan(fm)
    c1, c2, co = (c.contiguous() for c in fm._contexts(h, repeat))
    n, d, H = c1.shape[0], fm.frame_size, c1.shape[1]
    U = torch.empty(d, n, device=h.device)
    for v in range(d):  # one call per value, as the plain sampler draws
        U[v] = torch.rand(n, device=h.device, generator=generator)
    X = torch.empty(n, d, device=h.device)
    A1 = torch.empty(n, H, device=h.device) if debug else X
    A2 = torch.empty(n, H, device=h.device) if debug else X
    if live is None:
        L, use = kp["G1"], 0
    else:
        L, use = live.to(torch.int32).repeat_interleave(repeat, 0).contiguous(), 1
    k(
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
            kp["I2"],
            kp["O2"],
            kp["I3"],
            kp["O3"],
            L,
            X,
            A1,
            A2,
            n,
            d,
            H,
            int(debug),
            use,
        ],
    )
    return (X, A1, A2) if debug else X
