"""The joint frame sampler as one persistent GPU kernel (decision 32).

Version 3 (``sampler_kernel``) launches three kernels per frame value, 720 a call, each a barrier
across the whole GPU, and every value rereads each row's hidden units from GPU memory. But every
row's sampling is independent of every other row's, so no barrier across rows is needed. Here one
kernel carries blocks of 32 rows through all the values, each block with only its own barriers,
and the number of blocks in flight (``BLOCKS``) can be set so that their hidden units (256 KB a
block) stay in the GPU's 4 MB cache rather than being reread from memory.

Each sum is formed exactly as version 3 forms it, in the library's orders for the model's shape
(``sampler_kernel.ORDERS``: for grid video, the frame's two halves for the first layer, 4 slices in
runs of 8 for the second and 8 lanes for the output; for state vectors, one sum, two halves and 16
lanes), from the same ranges of non-zero terms, and the first layer reads only each row's ones.
Every sample and hidden unit is meant to be the plain sampler's bit for bit
(``scripts/diagnostics/sampler_kernel_exact.py``).
"""

from __future__ import annotations

import os

import torch

from grounding.models.sampler_kernel import ORDERS, kernel_plan

# Blocks in flight. 16 x 256 KB of hidden units would fit the 4 MB cache, but every block in
# flight at once was fastest measured (2.0x the plain sampler against 0.3x at 16).
BLOCKS = int(os.environ.get("GROUNDING_K5_BLOCKS", "1000000"))

SRC = r"""
__device__ __forceinline__ float gelu(float s) {
    return s * 0.5f * (1.0f + erff(s * 0.70710678118654752440f));
}
// Per block of 32 rows (rb), units are stored unit by unit, 32 rows each: [rb][unit][32].
extern "C" __global__ void sample5(
    const float* __restrict__ W1, const float* __restrict__ B1,
    const float* __restrict__ W2, const float* __restrict__ B2,
    const float* __restrict__ WO, const float* __restrict__ BO,
    const float* __restrict__ C1T, const float* __restrict__ C2T,   // units x n
    const float* __restrict__ COT,                                  // values x n
    const float* __restrict__ U,                                    // values x n
    const int* __restrict__ G1, const int* __restrict__ G2,
    const int* __restrict__ I2, const int* __restrict__ O2,
    const int* __restrict__ I3, const int* __restrict__ O3,
    const int* __restrict__ LIVE,
    float* __restrict__ A1, float* __restrict__ A2,                 // n_blocks x H x 32
    int* __restrict__ ONES, int* __restrict__ NONE,                 // n_blocks x D x 32; n
    float* __restrict__ XT,                                          // values x n
    int n, int D, int H, int use_live, int split, int halves, int lanes)
{
    __shared__ float part[8][8][32];   // [warp][unit][lane]
    __shared__ int nu1s, nu2s;
    const int lane = threadIdx.x, w = threadIdx.y;   // 32 x 8
    const int nblocks = (n + 31) / 32;
    for (int rb = blockIdx.x; rb < nblocks; rb += gridDim.x) {
        const int row = rb * 32 + lane;
        const bool ok = row < n && !(use_live && !LIVE[row]);
        float* a1 = A1 + (long)rb * H * 32;
        float* a2 = A2 + (long)rb * H * 32;
        int* ones = ONES + (long)rb * D * 32;
        for (int i = w * 32 + lane; i < H * 32; i += 256) { a1[i] = 0.0f; a2[i] = 0.0f; }
        if (w == 0 && row < n) NONE[row] = 0;
        __syncthreads();
        for (int v = 0; v < D; ++v) {
            const int* g1 = G1 + v * 8;
            const int* g2 = G2 + v * 8;
            if (w == 0 && lane == 0) {
                int a = 0, b = 0;
                while (a < 8 && g1[a] >= 0) ++a;
                while (b < 8 && g2[b] >= 0) ++b;
                nu1s = a;
                nu2s = b;
            }
            __syncthreads();
            const int nu1 = nu1s, nu2 = nu2s;
            // 1. first layer: task (unit q, half c) for warp w, w + 8
            for (int task = w; task < nu1 * 2; task += 8) {
                int q = task >> 1, c = task & 1;
                float acc = 0.0f;
                if (ok) {
                    int u = g1[q];
                    int k0 = c ? split : 0, k1 = c ? v : min(v, split);
                    const float* wr = W1 + (long)u * D;
                    int m = NONE[row];
                    for (int i = 0; i < m; ++i) {
                        int k = ones[i * 32 + lane];
                        if (k >= k1) break;
                        if (k >= k0) acc = fmaf(1.0f, __ldg(wr + k), acc);
                    }
                }
                part[c][q][lane] = acc;
            }
            __syncthreads();
            if (w == 0 && ok) {
                for (int q = 0; q < nu1; ++q) {
                    int u = g1[q];
                    float m = part[0][q][lane] + part[1][q][lane];
                    a1[u * 32 + lane] = gelu((m + B1[u]) + C1T[(long)u * n + row]);
                }
            }
            __syncthreads();
            // 2. second layer: warp w takes slice w % 4 for units w / 4, w / 4 + 2, ...
            {
                const int sl = w & 3, q0 = w >> 2;
                // Running sums in registers: a fixed, unrolled loop over the 4 slots (indexing
                // them by a variable bound put them in local memory); each slot's weight row.
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const float* wr[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    wr[j] = W2 + (long)(q0 + 2 * j < nu2 ? g2[q0 + 2 * j] : 0) * H;
                if (ok && halves) {  // two halves of the units, each one running sum
                    int h0 = sl * (H / 2), h1 = (sl + 1) * (H / 2);
                    for (int iv = O2[v]; sl < 2 && iv < O2[v + 1]; ++iv) {
                        int k0 = max(I2[2 * iv], h0), k1 = min(I2[2 * iv + 1], h1);
                        for (int k = k0; k < k1; ++k) {
                            float av = a1[k * 32 + lane];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (q0 + 2 * j < nu2) acc[j] = fmaf(av, __ldg(wr[j] + k), acc[j]);
                        }
                    }
                } else if (ok) {
                    for (int iv = O2[v]; iv < O2[v + 1]; ++iv) {
                        int a0 = I2[2 * iv], z = I2[2 * iv + 1];
                        int run = a0 >> 3;
                        run += (sl - (run & 3) + 4) & 3;
                        for (; run * 8 < z; run += 4) {
                            int k0 = max(a0, run * 8), k1 = min(z, run * 8 + 8);
                            #pragma unroll 8
                            for (int k = k0; k < k1; ++k) {
                                float av = a1[k * 32 + lane];
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    if (q0 + 2 * j < nu2)
                                        acc[j] = fmaf(av, __ldg(wr[j] + k), acc[j]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (q0 + 2 * j < nu2) part[sl][q0 + 2 * j][lane] = acc[j];
            }
            __syncthreads();
            if (w == 0 && ok) {
                for (int q = 0; q < nu2; ++q) {
                    int u = g2[q];
                    float m = halves ? part[0][q][lane] + part[1][q][lane]
                                     : (part[0][q][lane] + part[1][q][lane])
                                       + (part[2][q][lane] + part[3][q][lane]);
                    a2[u * 32 + lane] = gelu((m + B2[u]) + C2T[(long)u * n + row]);
                }
            }
            __syncthreads();
            // 3. output: lane groups (term k to group k % lanes); warp w takes groups w, w + 8
            for (int gr = w, slot = 0; gr < lanes; gr += 8, ++slot) {
                float acc = 0.0f;
                if (ok) {
                    const float* wo = WO + (long)v * H;
                    for (int iv = O3[v]; iv < O3[v + 1]; ++iv) {
                        int a0 = I3[2 * iv], z = I3[2 * iv + 1];
                        #pragma unroll 4
                        for (int k = a0 + ((gr - a0 % lanes) + lanes) % lanes; k < z; k += lanes)
                            acc = fmaf(a2[k * 32 + lane], __ldg(wo + k), acc);
                    }
                }
                part[w][slot][lane] = acc;
            }
            __syncthreads();
            if (w == 0 && row < n) {
                float val = 0.0f;
                if (ok) {
                    float m;
                    if (lanes == 8) {  // halving
                        float p0 = part[0][0][lane] + part[4][0][lane];
                        float p1 = part[1][0][lane] + part[5][0][lane];
                        float p2 = part[2][0][lane] + part[6][0][lane];
                        float p3 = part[3][0][lane] + part[7][0][lane];
                        p0 = p0 + p2;
                        p1 = p1 + p3;
                        m = p0 + p1;
                    } else {  // in order: group gr is part[gr % 8][gr / 8]
                        m = part[0][0][lane];
                        for (int gr = 1; gr < lanes; ++gr) m = m + part[gr % 8][gr / 8][lane];
                    }
                    float l = ((m + BO[v]) + COT[(long)v * n + row]);
                    val = U[(long)v * n + row] < 1.0f / (1.0f + expf(-l)) ? 1.0f : 0.0f;
                    if (val != 0.0f) {
                        int m = NONE[row];
                        ones[m * 32 + lane] = v;
                        NONE[row] = m + 1;
                    }
                }
                XT[(long)v * n + row] = val;
            }
            __syncthreads();
        }
    }
}
"""

_KERNEL: dict = {}


def _kernel():
    if "k" not in _KERNEL:
        _KERNEL["k"] = torch.cuda._compile_kernel(SRC, "sample5", nvcc_options=["--fmad=false"])
    return _KERNEL["k"]


@torch.no_grad()
def sample_kernel(fm, h: torch.Tensor, generator, repeat: int = 1, debug: bool = False, live=None):
    """``fm.sample_next(h, generator, repeat)`` computed by the kernel (as version 3's, with the
    same arguments and results)."""
    kp = kernel_plan(fm)
    k = _kernel()
    split, halves, lanes = ORDERS[(fm.frame_size, fm.joint.l1.weight.shape[0])]
    c1, c2, co = fm._contexts(h, repeat)
    n, d, H = c1.shape[0], fm.frame_size, c1.shape[1]
    C1T, C2T, COT = c1.T.contiguous(), c2.T.contiguous(), co.T.contiguous()
    U = torch.empty(d, n, device=h.device)
    for v in range(d):  # one call per value, as the plain sampler draws
        U[v] = torch.rand(n, device=h.device, generator=generator)
    nb = (n + 31) // 32
    A1 = torch.empty(nb, H, 32, device=h.device)
    A2 = torch.empty(nb, H, 32, device=h.device)
    ONES = torch.empty(nb, d, 32, dtype=torch.int32, device=h.device)
    NONE = torch.empty(n, dtype=torch.int32, device=h.device)
    XT = torch.empty(d, n, device=h.device)
    if live is None:
        L, use = kp["G1"], 0
    else:
        L, use = live.to(torch.int32).repeat_interleave(repeat, 0).contiguous(), 1
    k(
        grid=(min(nb, BLOCKS), 1, 1),
        block=(32, 8, 1),
        args=[
            kp["W1"],
            kp["B1"],
            kp["W2"],
            kp["B2"],
            kp["WO"],
            kp["BO"],
            C1T,
            C2T,
            COT,
            U,
            kp["G1"],
            kp["G2"],
            kp["I2"],
            kp["O2"],
            kp["I3"],
            kp["O3"],
            L,
            A1,
            A2,
            ONES,
            NONE,
            XT,
            n,
            d,
            H,
            use,
            split,
            int(halves),
            lanes,
        ],
    )
    X = XT.T.contiguous()
    if not debug:
        return X

    def rows(A):  # [block][unit][32] -> rows x units
        return A.permute(0, 2, 1).reshape(nb * 32, H)[:n].contiguous()

    return X, rows(A1), rows(A2)
