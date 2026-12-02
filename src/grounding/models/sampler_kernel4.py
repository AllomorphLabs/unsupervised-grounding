"""The joint frame sampler as one GPU kernel with each row's units kept on chip (decision 32).

Version 3 (``sampler_kernel``) keeps the frame and hidden units in GPU memory and, at every
value, rereads every unit computed so far for every row: about 8 GB of reads per call, its
floor. Here each block of 256 threads owns 8 rows for the whole frame, holding their frame and
both hidden layers in shared memory (about 80 KB), and works through the values in order. At
each value the weights it needs are staged into shared memory in contiguous tiles, read once per
block and used for all 8 rows.

At each value, three phases form each sum split across threads exactly as the GPU's matrix
library splits it for the plain sampler's products (see ``sampler_kernel``):

1. frame x first layer: per row and new unit, running fused multiply-add sums over the frame's
   two halves (``split1``), then added;
2. first x second layer: per row, new unit and slice (terms dealt to 4 slices in runs of 8), a
   running fused multiply-add sum in index order; combined as ``(s0 + s1) + (s2 + s3)``;
3. second layer x output: per row and lane (term ``k`` to lane ``k % 8``), likewise; combined by
   halving; then the draw.

The terms with non-zero weights form a few contiguous ranges of units at each value (the
network's masks give unit k a degree of k mod the frame size), listed once per model. A term with
a zero weight or a zero frame value adds exactly zero, so leaving it out changes nothing. Every
sample and hidden unit is meant to be the plain sampler's bit for bit
(``scripts/diagnostics/sampler_kernel_exact.py``).
"""

from __future__ import annotations

import torch

ROWS = 8
THREADS = 256
TILE = 128  # weight terms staged at a time
# The first product's split point: the library sums the frame's two halves separately
# (``ampere_sgemm_32x128_tn``; found by ``gemm_order_search.py`` for 240 values).


def split1(d: int) -> int:
    return (d + 1) // 2


SRC = r"""
#define ROWS 8
#define GMAX 8
#define TILE 128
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
    int n, int D, int H, int debug, int use_live, int split1)
{
    extern __shared__ float sm[];
    float* x = sm;                          // ROWS x D
    float* a1 = x + ROWS * D;               // ROWS x H
    float* a2 = a1 + ROWS * H;              // ROWS x H
    float* wt = a2 + ROWS * H;              // GMAX x TILE: staged second-layer weights
    float* wo = wt + GMAX * TILE;           // H: the output weights of this value
    float* p = wo + H;                      // ROWS x GMAX x 4 partial sums
    __shared__ int live[ROWS];
    __shared__ int nu1, nu2;
    const int row0 = blockIdx.x * ROWS;
    const int tid = threadIdx.x;
    if (tid < ROWS) live[tid] = (row0 + tid < n) && (!use_live || LIVE[row0 + tid]);
    for (int i = tid; i < ROWS * D; i += blockDim.x) x[i] = 0.0f;
    for (int i = tid; i < 2 * ROWS * H; i += blockDim.x) a1[i] = 0.0f;  // a1 and a2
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
        if (tid == 0) {
            int a = 0, b = 0;
            while (a < GMAX && g1[a] >= 0) ++a;
            while (b < GMAX && g2[b] >= 0) ++b;
            nu1 = a;
            nu2 = b;
        }
        // stage this value's output weights over their ranges
        for (int iv = O3[v]; iv < O3[v + 1]; ++iv) {
            int a = I3[2 * iv], z = I3[2 * iv + 1];
            for (int k = a + tid; k < z; k += blockDim.x) wo[k] = WO[(long)v * H + k];
        }
        __syncthreads();
        // 1. first layer: thread (row, unit); two running sums split at split1
        if (tid < ROWS * GMAX) {
            int r = tid / GMAX, q = tid % GMAX;
            if (q < nu1 && live[r]) {
                int u = g1[q];
                const float* w = W1 + (long)u * D;
                const float* xr = x + r * D;
                float s0 = 0.0f, s1 = 0.0f;
                int e0 = min(v, split1);
                for (int k = 0; k < e0; ++k)
                    if (xr[k] != 0.0f) s0 = fmaf(xr[k], __ldg(w + k), s0);
                for (int k = split1; k < v; ++k)
                    if (xr[k] != 0.0f) s1 = fmaf(xr[k], __ldg(w + k), s1);
                float m = s0 + s1;
                a1[r * H + u] = gelu((m + B1[u]) + C1[(long)(row0 + r) * H + u]);
            }
        }
        __syncthreads();
        // 2. second layer: thread (row, unit, slice), over staged tiles of the ranges
        const int r2 = tid / (GMAX * 4), q2 = (tid / 4) % GMAX, s2 = tid % 4;
        const bool act2 = q2 < nu2 && live[r2];
        float acc = 0.0f;
        for (int iv = O2[v]; iv < O2[v + 1]; ++iv) {
            int a = I2[2 * iv], z = I2[2 * iv + 1];
            for (int t0 = a; t0 < z; t0 += TILE) {
                int t1 = min(z, t0 + TILE);
                for (int i = tid; i < nu2 * (t1 - t0); i += blockDim.x) {
                    int q = i / (t1 - t0), k = t0 + i % (t1 - t0);
                    wt[q * TILE + (k - t0)] = W2[(long)g2[q] * H + k];
                }
                __syncthreads();
                if (act2) {
                    const float* ar = a1 + r2 * H;
                    const float* wq = wt + q2 * TILE - t0;
                    int run = t0 >> 3;
                    run += (s2 - (run & 3) + 4) & 3;  // this slice's first run of 8 in the tile
                    for (; run * 8 < t1; run += 4) {
                        int k0 = max(t0, run * 8), k1 = min(t1, run * 8 + 8);
                        #pragma unroll
                        for (int k = k0; k < k1; ++k) acc = fmaf(ar[k], wq[k], acc);
                    }
                }
                __syncthreads();
            }
        }
        if (act2) p[(r2 * GMAX + q2) * 4 + s2] = acc;
        __syncthreads();
        if (tid < ROWS * GMAX) {
            int r = tid / GMAX, q = tid % GMAX;
            if (q < nu2 && live[r]) {
                const float* pp = p + (r * GMAX + q) * 4;
                float m = (pp[0] + pp[1]) + (pp[2] + pp[3]);
                int u = g2[q];
                a2[r * H + u] = gelu((m + B2[u]) + C2[(long)(row0 + r) * H + u]);
            }
        }
        __syncthreads();
        // 3. output: thread (row, lane), from the staged output weights
        if (tid < ROWS * 8) {
            int r = tid / 8, l = tid % 8;
            float s = 0.0f;
            if (live[r]) {
                const float* ar = a2 + r * H;
                for (int iv = O3[v]; iv < O3[v + 1]; ++iv) {
                    int a = I3[2 * iv], z = I3[2 * iv + 1];
                    #pragma unroll 4
                    for (int k = a + ((l - a % 8) + 8) % 8; k < z; k += 8)
                        s = fmaf(ar[k], wo[k], s);
                }
            }
            p[r * 8 + l] = s;  // the second layer's partials are no longer needed
        }
        __syncthreads();
        if (tid < ROWS) {
            int r = tid, row = row0 + r;
            if (row < n) {
                float val = 0.0f;
                if (live[r]) {
                    const float* pp = p + r * 8;
                    float g0 = pp[0] + pp[4], gg1 = pp[1] + pp[5], gg2 = pp[2] + pp[6];
                    float g3 = pp[3] + pp[7];
                    g0 = g0 + gg2;
                    gg1 = gg1 + g3;
                    float l = ((g0 + gg1) + BO[v]) + CO[(long)row * D + v];
                    float uu = U[(long)v * n + row];
                    val = uu < 1.0f / (1.0f + expf(-l)) ? 1.0f : 0.0f;
                }
                x[r * D + v] = val;
                X[(long)row * D + v] = val;
            }
        }
        __syncthreads();
    }
    if (debug) {
        for (int i = tid; i < ROWS * H; i += blockDim.x) {
            int r = i / H, k = i % H, row = row0 + r;
            if (row < n) {
                A1out[(long)row * H + k] = a1[r * H + k];
                A2out[(long)row * H + k] = a2[r * H + k];
            }
        }
    }
}
"""

_KERNEL: dict = {}


def _shared_bytes(d: int, H: int) -> int:
    return 4 * (ROWS * d + 2 * ROWS * H + 8 * TILE + H + ROWS * 8 * 4)


def _kernel(d: int = 256, H: int = 1024):
    """The kernel, compiled on first use and allowed the shared memory a frame of ``d`` values
    and ``H`` hidden units needs."""
    if "k" not in _KERNEL:
        _KERNEL["k"] = torch.cuda._compile_kernel(SRC, "sample4", nvcc_options=["--fmad=false"])
        _KERNEL["shared"] = 0
    need = _shared_bytes(d, H)
    if need > _KERNEL["shared"]:
        _KERNEL["k"].set_shared_memory_config(need)
        _KERNEL["shared"] = need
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
    kp = kernel_plan(fm)
    c1, c2, co = (c.contiguous() for c in fm._contexts(h, repeat))
    n, d, H = c1.shape[0], fm.frame_size, c1.shape[1]
    k = _kernel(d, H)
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
            split1(d),
        ],
        shared_mem=_shared_bytes(d, H),
    )
    return (X, A1, A2) if debug else X
