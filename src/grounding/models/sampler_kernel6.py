"""The joint frame sampler, once per distinct state (decision 32).

Version 5 (``sampler_kernel5``) carries blocks of 32 rows through all the frame values, and is
limited by memory traffic: at every value each row rereads its hidden units. But a row's hidden
units and logit at value ``v`` depend only on its context and the values it drew before ``v``, and
in the filter most rows share both with another row: a particle's candidates share its context,
copies of one particle after resampling share it too, and frames are sparse, so they draw the
same values for long stretches (``scripts/diagnostics/sampler_prefix_classes.py``: averaged over
values, 32% of rows are distinct states). Only their uniform draws differ.

So here rows with bit-identical contexts are packed together, 32 to a block, and each block keeps
one set of hidden units per distinct state (a "node"), in its lowest lanes. At each value every
node computes its logit once, exactly as version 5 computes a row's (the same sums in the same
orders, from the same context), and every row draws with its own uniform number against its
node's logit. When a node's rows draw different values it splits: the rows that drew a one move
to a new node, which starts as a copy of the old one's hidden units. Lanes with no node load
nothing, so memory traffic falls with the number of states. Every sample and hidden unit is meant
to be the plain sampler's bit for bit (``scripts/diagnostics/sampler_kernel_exact.py``).
"""

from __future__ import annotations

import torch

from grounding.models.sampler_kernel import ORDERS, kernel_plan

SRC = r"""
__device__ __forceinline__ float gelu(float s) {
    return s * 0.5f * (1.0f + erff(s * 0.70710678118654752440f));
}
// Per block of 32 slots (rb): node state stored unit by unit, 32 nodes each: [rb][unit][32].
// PERM: slot -> row (-1: padding); GID: slot -> context group (-1: a row whose frame is unused).
extern "C" __global__ void sample6(
    const float* __restrict__ W1, const float* __restrict__ B1,
    const float* __restrict__ W2, const float* __restrict__ B2,
    const float* __restrict__ WO, const float* __restrict__ BO,
    const float* __restrict__ C1T, const float* __restrict__ C2T,   // units x n
    const float* __restrict__ COT,                                  // values x n
    const float* __restrict__ U,                                    // values x n
    const int* __restrict__ G1, const int* __restrict__ G2,
    const int* __restrict__ I2, const int* __restrict__ O2,
    const int* __restrict__ I3, const int* __restrict__ O3,
    const int* __restrict__ PERM, const int* __restrict__ GID,
    float* __restrict__ A1, float* __restrict__ A2,                 // n_blocks x H x 32
    int* __restrict__ ONES, int* __restrict__ NODE,                 // n_blocks x D x 32; n
    float* __restrict__ XT,                                         // values x n
    int n, int nslots, int D, int H, int split, int halves, int lanes)
{
    __shared__ float part[8][8][32];   // [warp][unit][lane]
    __shared__ int nu1s, nu2s, nn, ncp;
    __shared__ int nd[32], rep[32], none[32], add1[32], xs[32], cps[32], cpd[32];
    __shared__ float lg[32];
    const int lane = threadIdx.x, w = threadIdx.y, tid = w * 32 + lane;   // 32 x 8
    const int nblocks = nslots / 32;
    for (int rb = blockIdx.x; rb < nblocks; rb += gridDim.x) {
        float* a1 = A1 + (long)rb * H * 32;
        float* a2 = A2 + (long)rb * H * 32;
        int* ones = ONES + (long)rb * D * 32;
        for (int i = tid; i < H * 32; i += 256) { a1[i] = 0.0f; a2[i] = 0.0f; }
        if (tid == 0) {  // one node per context group in the block, numbered in slot order
            int m = 0;
            for (int s = 0; s < 32; ++s) {
                int g = GID[rb * 32 + s];
                nd[s] = -1;
                if (g < 0) continue;
                for (int s2 = 0; s2 < s; ++s2)
                    if (GID[rb * 32 + s2] == g) { nd[s] = nd[s2]; break; }
                if (nd[s] < 0) { nd[s] = m; rep[m] = PERM[rb * 32 + s]; ++m; }
            }
            nn = m;
        }
        if (w == 0) none[lane] = 0;
        __syncthreads();
        for (int v = 0; v < D; ++v) {
            const int* g1 = G1 + v * 8;
            const int* g2 = G2 + v * 8;
            if (tid == 0) {
                int a = 0, b = 0;
                while (a < 8 && g1[a] >= 0) ++a;
                while (b < 8 && g2[b] >= 0) ++b;
                nu1s = a;
                nu2s = b;
            }
            __syncthreads();
            const int nu1 = nu1s, nu2 = nu2s;
            const bool ok = lane < nn;           // this lane holds a node
            const int row = ok ? rep[lane] : 0;  // a row with the node's context
            // 1. first layer: task (unit q, half c) for warp w, w + 8
            for (int task = w; task < nu1 * 2; task += 8) {
                int q = task >> 1, c = task & 1;
                float acc = 0.0f;
                if (ok) {
                    int u = g1[q];
                    int k0 = c ? split : 0, k1 = c ? v : min(v, split);
                    const float* wr = W1 + (long)u * D;
                    int m = none[lane];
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
            if (w == 0 && ok) {  // the node's logit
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
                lg[lane] = ((m + BO[v]) + COT[(long)v * n + row]);
            }
            __syncthreads();
            if (w == 0) {  // each slot's draw, against its node's logit
                int r = PERM[rb * 32 + lane], j = nd[lane];
                int x = 0;
                if (j >= 0) x = U[(long)v * n + r] < 1.0f / (1.0f + expf(-lg[j])) ? 1 : 0;
                xs[lane] = x;
                if (r >= 0) XT[(long)v * n + r] = x ? 1.0f : 0.0f;
            }
            __syncthreads();
            if (tid == 0) {  // split nodes whose rows drew both values; the ones move
                int m = nn, c = 0;
                for (int j = 0; j < m; ++j) {
                    int h0 = 0, h1 = 0;
                    for (int s = 0; s < 32; ++s)
                        if (nd[s] == j) { if (xs[s]) h1 = 1; else h0 = 1; }
                    add1[j] = h1;
                    if (h0 && h1) {
                        for (int s = 0; s < 32; ++s)
                            if (nd[s] == j && xs[s]) nd[s] = nn;
                        rep[nn] = rep[j];
                        none[nn] = none[j];
                        add1[nn] = 1;
                        add1[j] = 0;
                        cps[c] = j;
                        cpd[c] = nn;
                        ++c;
                        ++nn;
                    }
                }
                ncp = c;
            }
            __syncthreads();
            for (int p = 0; p < ncp; ++p) {  // the new nodes' copies of the old ones' state
                int s = cps[p], t = cpd[p];
                for (int i = tid; i < H; i += 256) {
                    a1[i * 32 + t] = a1[i * 32 + s];
                    a2[i * 32 + t] = a2[i * 32 + s];
                }
                for (int i = tid; i < none[s]; i += 256) ones[i * 32 + t] = ones[i * 32 + s];
            }
            __syncthreads();
            if (w == 0 && lane < nn && add1[lane]) {
                ones[none[lane] * 32 + lane] = v;
                none[lane] = none[lane] + 1;
            }
            __syncthreads();
        }
        if (w == 0) {
            int r = PERM[rb * 32 + lane];
            if (r >= 0) NODE[r] = nd[lane] >= 0 ? rb * 32 + nd[lane] : -1;
        }
        __syncthreads();
    }
}
"""

_KERNEL: dict = {}


def _kernel():
    if "k" not in _KERNEL:
        _KERNEL["k"] = torch.cuda._compile_kernel(SRC, "sample6", nvcc_options=["--fmad=false"])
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
    dev = h.device
    C1T, C2T, COT = c1.T.contiguous(), c2.T.contiguous(), co.T.contiguous()
    U = torch.empty(d, n, device=dev)
    for v in range(d):  # one call per value, as the plain sampler draws
        U[v] = torch.rand(n, device=dev, generator=generator)
    # Context groups: contexts equal bit for bit. Given by the caller (``fm.sample_groups``,
    # one label per context; equal labels must mean bit-identical contexts), or found here by
    # comparing them as integers (so -0.0 and 0.0 differ), which waits for the GPU.
    g = getattr(fm, "sample_groups", None)
    if g is None or len(g) != len(h):
        _, g = torch.unique(h.contiguous().view(torch.int32), dim=0, return_inverse=True)
    grow = g.repeat_interleave(repeat, 0)
    if live is not None:
        grow = torch.where(live.repeat_interleave(repeat, 0).bool(), grow, -1)
    order = torch.argsort(grow, stable=True)
    nb = (n + 31) // 32
    PERM = torch.full((nb * 32,), -1, dtype=torch.int32, device=dev)
    GID = torch.full((nb * 32,), -1, dtype=torch.int32, device=dev)
    PERM[:n] = order.to(torch.int32)
    GID[:n] = grow[order].to(torch.int32)
    A1 = torch.empty(nb, H, 32, device=dev)
    A2 = torch.empty(nb, H, 32, device=dev)
    ONES = torch.empty(nb, d, 32, dtype=torch.int32, device=dev)
    NODE = torch.empty(n, dtype=torch.int32, device=dev)
    XT = torch.empty(d, n, device=dev)
    k(
        grid=(nb, 1, 1),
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
            PERM,
            GID,
            A1,
            A2,
            ONES,
            NODE,
            XT,
            n,
            nb * 32,
            d,
            H,
            split,
            int(halves),
            lanes,
        ],
    )
    X = XT.T.contiguous()
    if not debug:
        return X

    def rows(A):  # each row's node's units; rows without a node: zeros, as version 5
        flat = A.permute(0, 2, 1).reshape(nb * 32, H)
        node = NODE.long()
        out = flat[node.clamp(min=0)]
        return torch.where((node >= 0)[:, None], out, torch.zeros_like(out))

    return X, rows(A1), rows(A2)
