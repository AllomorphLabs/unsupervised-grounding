"""The joint frame sampler in GPU kernels that read only what they use (decision 32).

The plain sampler (``FrameModel._sample_eager``) draws a frame value by value. At each value it
computes a few new hidden units and one logit with three matrix products, and each product reads
every row's whole frame or hidden layer, although most weights there are exactly zero (the
network is masked). That is about 18 GB of reads per call at a grid search's size, and the
sampler is limited by them.

Here the frame and both hidden layers are kept in GPU memory column by column (one column per
value or unit, one entry per row), so that a warp of 32 rows reads one column in one
transaction. At each value three kernels compute the new first-layer units, the new second-layer
units and the logit, reading only the columns whose weights are not zero, each sum split across
warps exactly as the GPU's matrix library splits it for the plain sampler's products
(``scripts/diagnostics/gemm_order_probe.py``, ``gemm_order_search.py``):

- frame x first layer (``sgemm_32x128_tn``): the frame's two halves, each a running fused
  multiply-add sum, the two sums then added;
- first x second layer (``sgemm_32x32_sliced1x4``): 4 slices, terms dealt in runs of 8 (term ``k``
  to slice ``(k // 8) % 4``), each a running fused multiply-add sum, combined as
  ``(s0 + s1) + (s2 + s3)``;
- second layer x output (``gemvx``): 8 lanes, term ``k`` to lane ``k % 8``, each a running fused
  multiply-add sum, combined by halving (lane ``i`` takes ``i + 4``, then ``i + 2``, then
  ``i + 1``).

A term whose weight or input is exactly zero adds exactly zero to its running sum, so it is
skipped. The element-wise parts are PyTorch's own formulas in its order. The random draws are made
by PyTorch, one ``torch.rand`` call per value as in the plain sampler. Rows whose frames won't be
used (the particles of finished episodes) are skipped, their draws still made. Every sample, and
every hidden unit, is meant to be the plain sampler's bit for bit (``sampler_kernel_exact.py``).
"""

from __future__ import annotations

import torch

from grounding.models.sampler_kernel4 import _ranges

ROWS = 32  # rows per block: one warp's worth, so each column read is one transaction

SRC = r"""
__device__ __forceinline__ float gelu(float s) {
    return s * 0.5f * (1.0f + erff(s * 0.70710678118654752440f));
}

// New first-layer units at value v. Block: 32 rows x (units x 2 chunks) warps; warp w handles
// unit w / 2, chunk w % 2.
extern "C" __global__ void layer1(const int* __restrict__ ONEST, const int* __restrict__ NONE,
                                  const float* __restrict__ W1,
                                  const float* __restrict__ B1, const float* __restrict__ C1T,
                                  const int* __restrict__ G1, const int* __restrict__ LIVE,
                                  float* __restrict__ A1T, int n, int D, int v, int use_live,
                                  int split) {
    __shared__ float part[16][32];
    int lane = threadIdx.x, w = threadIdx.y;
    int row = blockIdx.x * 32 + lane;
    const int* g = G1 + v * 8;
    int q = w >> 1, chunk = w & 1;
    int u = g[q];
    bool ok = row < n && u >= 0 && !(use_live && !LIVE[row]);
    float acc = 0.0f;
    if (ok) {
        // Only the frame's ones add anything (each term is 1 x weight); they are kept in order,
        // one list per row (ONEST: list position x rows), so the sum is the same term for term.
        int k0 = chunk ? split : 0, k1 = chunk ? v : min(v, split);
        const float* wr = W1 + (long)u * D;
        int m = NONE[row];
        for (int i = 0; i < m; ++i) {
            int k = ONEST[(long)i * n + row];
            if (k >= k1) break;
            if (k >= k0) acc = fmaf(1.0f, __ldg(wr + k), acc);
        }
    }
    part[w][lane] = acc;
    __syncthreads();
    if (ok && chunk == 0) {
        float m = part[w][lane] + part[w + 1][lane];
        A1T[(long)u * n + row] = gelu((m + B1[u]) + C1T[(long)u * n + row]);
    }
}

// New second-layer units at value v. Block: 32 rows x 4 slice warps; each warp keeps a running
// sum per new unit.
extern "C" __global__ void layer2(const float* __restrict__ A1T, const float* __restrict__ W2,
                                  const float* __restrict__ B2, const float* __restrict__ C2T,
                                  const int* __restrict__ G2,
                                  const int* __restrict__ I2, const int* __restrict__ O2,
                                  const int* __restrict__ LIVE, float* __restrict__ A2T,
                                  int n, int H, int v, int use_live, int halves) {
    __shared__ float part[4][8][32];
    int lane = threadIdx.x, sl = threadIdx.y;
    int row = blockIdx.x * 32 + lane;
    const int* g = G2 + v * 8;
    int nu = 0;
    while (nu < 8 && g[nu] >= 0) ++nu;
    if (nu == 0) return;
    bool ok = row < n && !(use_live && !LIVE[row]);
    float acc[8];
    for (int q = 0; q < 8; ++q) acc[q] = 0.0f;
    if (ok && halves) {
        // Two halves of the units, each one running sum (warps 0 and 1; 2 and 3 add nothing).
        int h0 = sl * (H / 2), h1 = (sl + 1) * (H / 2);
        for (int iv = O2[v]; sl < 2 && iv < O2[v + 1]; ++iv) {
            int k0 = max(I2[2 * iv], h0), k1 = min(I2[2 * iv + 1], h1);
            for (int k = k0; k < k1; ++k) {
                float a = A1T[(long)k * n + row];
                for (int q = 0; q < nu; ++q)
                    acc[q] = fmaf(a, __ldg(W2 + (long)g[q] * H + k), acc[q]);
            }
        }
    } else if (ok) {
        // The contiguous ranges of terms with non-zero weights; this slice's runs of 8 in each.
        for (int iv = O2[v]; iv < O2[v + 1]; ++iv) {
            int a0 = I2[2 * iv], z = I2[2 * iv + 1];
            int run = a0 >> 3;
            run += (sl - (run & 3) + 4) & 3;
            for (; run * 8 < z; run += 4) {
                int k0 = max(a0, run * 8), k1 = min(z, run * 8 + 8);
                #pragma unroll 8
                for (int k = k0; k < k1; ++k) {
                    float a = A1T[(long)k * n + row];
                    for (int q = 0; q < nu; ++q)
                        acc[q] = fmaf(a, __ldg(W2 + (long)g[q] * H + k), acc[q]);
                }
            }
        }
    }
    for (int q = 0; q < nu; ++q) part[sl][q][lane] = acc[q];
    __syncthreads();
    if (ok) {  // every slice warp writes the units q = sl, sl + 4, ...
        for (int q = sl; q < nu; q += 4) {
            float m = halves ? part[0][q][lane] + part[1][q][lane]
                             : (part[0][q][lane] + part[1][q][lane])
                               + (part[2][q][lane] + part[3][q][lane]);
            int u = g[q];
            A2T[(long)u * n + row] = gelu((m + B2[u]) + C2T[(long)u * n + row]);
        }
    }
}

// The logit at value v and its draw. Block: 32 rows x 8 lane warps, combined by halving.
extern "C" __global__ void out_draw(const float* __restrict__ A2T, const float* __restrict__ WO,
                                    const float* __restrict__ BO, const float* __restrict__ COT,
                                    const float* __restrict__ U, const int* __restrict__ I3,
                                    const int* __restrict__ O3, const int* __restrict__ LIVE,
                                    float* __restrict__ XT, int* __restrict__ ONEST,
                                    int* __restrict__ NONE, int n, int H, int v, int use_live,
                                    int lanes) {
    __shared__ float part[16][32];
    int lane = threadIdx.x, ln = threadIdx.y;
    int row = blockIdx.x * 32 + lane;
    bool ok = row < n && !(use_live && !LIVE[row]);
    float acc = 0.0f;
    if (ok) {
        const float* w = WO + (long)v * H;
        for (int iv = O3[v]; iv < O3[v + 1]; ++iv) {
            int a0 = I3[2 * iv], z = I3[2 * iv + 1];
            #pragma unroll 4
            for (int k = a0 + ((ln - a0 % lanes) + lanes) % lanes; k < z; k += lanes)
                acc = fmaf(A2T[(long)k * n + row], __ldg(w + k), acc);
        }
    }
    part[ln][lane] = acc;
    __syncthreads();
    if (ln == 0 && row < n) {
        if (!ok) { XT[(long)v * n + row] = 0.0f; return; }
        float m;
        if (lanes == 8) {  // halving
            float p0 = part[0][lane] + part[4][lane], p1 = part[1][lane] + part[5][lane];
            float p2 = part[2][lane] + part[6][lane], p3 = part[3][lane] + part[7][lane];
            p0 = p0 + p2;
            p1 = p1 + p3;
            m = p0 + p1;
        } else {  // in order
            m = part[0][lane];
            for (int i = 1; i < lanes; ++i) m = m + part[i][lane];
        }
        float l = ((m + BO[v]) + COT[(long)v * n + row]);
        float u = U[(long)v * n + row];
        float val = u < 1.0f / (1.0f + expf(-l)) ? 1.0f : 0.0f;
        XT[(long)v * n + row] = val;
        if (val != 0.0f) {
            int m = NONE[row];
            ONEST[(long)m * n + row] = v;
            NONE[row] = m + 1;
        }
    }
}
"""

_KERNEL: dict = {}


def _kernel() -> dict:
    """The three kernels, compiled on first use (before any CUDA graph records)."""
    if not _KERNEL:
        for name in ("layer1", "layer2", "out_draw"):
            _KERNEL[name] = torch.cuda._compile_kernel(SRC, name, nvcc_options=["--fmad=false"])
    return _KERNEL


# The library's orders for the plain sampler's products, by (frame values, hidden units), as found
# by scripts/diagnostics/gemm_order_search.py on this GPU and library: (first layer split point,
# second layer in two halves rather than 4 slices of runs of 8, output lanes). Any other shape
# uses the plain sampler until its orders are found and checked.
ORDERS = {
    (240, 1024): (120, False, 8),  # grid video, pilot-derived worlds
    (45, 256): (45, True, 16),  # state vectors, pilot-derived worlds
}


def supported(fm) -> bool:
    j = fm.joint
    return j is not None and (fm.frame_size, j.l1.weight.shape[0]) in ORDERS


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
    I2, O2, I3, O3 = [], [0], [], [0]
    W2c, WOc = W2.cpu(), wo.cpu()
    n1 = 0
    for v in range(d):
        g1, _, _, g2, _, _ = plan[v]
        for G, g in ((G1, g1), (G2, g2)):
            if g is not None:
                if len(g) > 8:
                    raise ValueError("more than 8 new units at one value")
                G[v, : len(g)] = g.cpu().int()
        if g1 is not None:
            n1 = max(n1, len(g1))
        nz = (W2c[g2.cpu()] != 0).any(0) if g2 is not None else torch.zeros(H, dtype=torch.bool)
        for starts, offsets, mask in ((I2, O2, nz), (I3, O3, WOc[v] != 0)):
            starts += _ranges(mask)
            offsets.append(len(starts) // 2)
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
        "I2": torch.tensor(I2, dtype=torch.int32, device=dev),
        "O2": torch.tensor(O2, dtype=torch.int32, device=dev),
        "I3": torch.tensor(I3, dtype=torch.int32, device=dev),
        "O3": torch.tensor(O3, dtype=torch.int32, device=dev),
        "n1": n1,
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
    split, halves, lanes = ORDERS[(fm.frame_size, fm.joint.l1.weight.shape[0])]
    c1, c2, co = fm._contexts(h, repeat)
    n, d, H = c1.shape[0], fm.frame_size, c1.shape[1]
    C1T, C2T, COT = c1.T.contiguous(), c2.T.contiguous(), co.T.contiguous()
    U = torch.empty(d, n, device=h.device)
    for v in range(d):  # one call per value, as the plain sampler draws
        U[v] = torch.rand(n, device=h.device, generator=generator)
    XT = torch.zeros(d, n, device=h.device)
    ONEST = torch.empty(d, n, dtype=torch.int32, device=h.device)  # each row's ones, in order
    NONE = torch.zeros(n, dtype=torch.int32, device=h.device)
    A1T = torch.zeros(H, n, device=h.device)
    A2T = torch.zeros(H, n, device=h.device)
    if live is None:
        L, use = kp["G1"], 0  # any int tensor: unread
    else:
        L, use = live.to(torch.int32).repeat_interleave(repeat, 0).contiguous(), 1
    grid = ((n + ROWS - 1) // ROWS, 1, 1)
    b1 = (32, 2 * max(1, kp["n1"]), 1)
    for v in range(d):
        k["layer1"](
            grid=grid,
            block=b1,
            args=[
                ONEST,
                NONE,
                kp["W1"],
                kp["B1"],
                C1T,
                kp["G1"],
                L,
                A1T,
                n,
                d,
                v,
                use,
                split,
            ],
        )
        k["layer2"](
            grid=grid,
            block=(32, 4, 1),
            args=[
                A1T,
                kp["W2"],
                kp["B2"],
                C2T,
                kp["G2"],
                kp["I2"],
                kp["O2"],
                L,
                A2T,
                n,
                H,
                v,
                use,
                int(halves),
            ],
        )
        k["out_draw"](
            grid=grid,
            block=(32, lanes, 1),
            args=[
                A2T,
                kp["WO"],
                kp["BO"],
                COT,
                U,
                kp["I3"],
                kp["O3"],
                L,
                XT,
                ONEST,
                NONE,
                n,
                H,
                v,
                use,
                lanes,
            ],
        )
    X = XT.T.contiguous()
    return (X, A1T.T.contiguous(), A2T.T.contiguous()) if debug else X
