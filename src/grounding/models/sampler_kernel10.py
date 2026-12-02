"""The joint frame sampler on chip, once per distinct state (decision 32).

Version 9 (``sampler_kernel9``) keeps every row's hidden units in registers, half a warp a row. But
a row's hidden units and logit at value ``v`` depend only on its context and the values it drew
before ``v``, and in the filter most rows share both with another row (version 6's observation:
about a third are distinct states). Here each half warp holds one distinct state (a "node"): rows
with bit-identical contexts are packed into blocks, each block starts with one node per context,
every node computes its logit once, exactly as version 9 computes a row's, and every row draws with
its own uniform number against its node's logit. When a node's rows draw different values it
splits: the rows that drew a one move to a new node, in a free half warp, which first receives a
copy of the old one's registers through shared memory. A block holds more rows than half warps;
if it runs out of half warps it marks its rows and stops, and version 9 then computes those rows
(every row's samples are determined by its context and draws, so either way they are the same).

Every sample and hidden unit is meant to be the plain sampler's bit for bit
(``scripts/diagnostics/sampler_kernel_exact.py``).
"""

from __future__ import annotations

import torch

from grounding.models.sampler_kernel import ORDERS, kernel_plan

RPB = 24  # nodes per block, two to a warp
RS = 48  # rows per block


def _setreg(name: str, n: int) -> str:
    cases = " ".join(f"case {i}: {name}[{i}] = val; break;" for i in range(n))
    return f"switch (idx) {{ {cases} }}"


SRC = (
    (
        r"""
#define H 1024
#define D 240
#define SPLIT 120
#define RPB """
        + str(RPB)
        + r"""
#define NT (RPB * 16)
#define RS 48
#define S2 1028   // 16-byte rows; each quarter-warp's wide loads on distinct banks
// The output row by lane: lane g's terms k = 8 (64 h + i) + g at g * 136 + h * 68 + i.
#define WOT(k) (((k) & 7) * 136 + (((k) >> 9) & 1) * 68 + (((k) >> 3) & 63))
#define WOSZ 1088
#define OFF2 (5 * D)
#define OFFO (OFF2 + 5 * S2)
#define OFFC (OFFO + WOSZ)
#define NCX 12
#define OFFB (OFFC + RS * NCX)  // the value's biases: B1 x 5, B2 x 5, BO
#define BUF (OFFB + 12 + ((OFFB + 12) & 3 ? 4 - ((OFFB + 12) & 3) : 0))  // 16-byte multiple
#define FULL 0xffffffffu

__device__ __forceinline__ float gelu(float s) {
    return s * 0.5f * (1.0f + erff(s * 0.70710678118654752440f));
}

__device__ __forceinline__ void cpa16(float* dst, const float* src) {
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void cpa(float* dst, const float* src) {
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}

// Value vn's staging into buffer b, by copies that run while the block goes on: the weights for
// every row; then, per row, the contexts of the value's new units, the output's context and the
// row's uniform draw.
#define STAGE(vn, b)                                                                          \
    {                                                                                         \
        const int na_ = nut[2 * (vn)], nb_ = nut[2 * (vn) + 1];                               \
        float* buf_ = sm + (b) * BUF;                                                         \
        const int* gu = gt + (vn) * 10;                                                       \
        for (int e = tid; e < na_ * (D / 4); e += NT) {                                       \
            int c = e / (D / 4), k = 4 * (e - c * (D / 4));                                   \
            cpa16(buf_ + c * D + k, W1 + (long)gu[c] * D + k);                                \
        }                                                                                     \
        for (int e = tid; e < nb_ * (H / 4); e += NT) {                                       \
            int c = e >> 8, k = 4 * (e & 255);                                                \
            cpa16(buf_ + OFF2 + c * S2 + k, W2 + (long)gu[5 + c] * H + k);                    \
        }                                                                                     \
        for (int e = tid; e < H; e += NT) cpa(buf_ + OFFO + WOT(e), WO + (long)(vn) * H + e); \
        for (int e = tid; e < RS * NCX; e += NT) {                                           \
            int rr = e / NCX, f = e - rr * NCX, rw = rows[rr];                                \
            const float* src = nullptr;                                                       \
            if (rw >= 0) {                                                                    \
                if (f < 5) { if (f < na_) src = C1T + (long)gu[f] * n + rw; }                 \
                else if (f < 10) { if (f - 5 < nb_) src = C2T + (long)gu[f] * n + rw; }       \
                else if (f == 10) src = COT + (long)(vn) * n + rw;                            \
                else src = U + (long)(vn) * n + rw;                                           \
            }                                                                                 \
            if (src) cpa(buf_ + OFFC + e, src);                                               \
        }                                                                                     \
        if (tid < 11) {                                                                       \
            const float* src = nullptr;                                                       \
            if (tid < 5) { if (tid < na_) src = B1 + gu[tid]; }                               \
            else if (tid < 10) { if (tid - 5 < nb_) src = B2 + gu[tid]; }                     \
            else src = BO + (vn);                                                             \
            if (src) cpa(buf_ + OFFB + tid, src);                                             \
        }                                                                                     \
        asm volatile("cp.async.commit_group;\n" ::);                                          \
    }

extern "C" __global__ void __launch_bounds__(NT, 1) sample10(
    const float* __restrict__ W1, const float* __restrict__ B1,
    const float* __restrict__ W2, const float* __restrict__ B2,
    const float* __restrict__ WO, const float* __restrict__ BO,
    const float* __restrict__ C1T, const float* __restrict__ C2T,   // units x n
    const float* __restrict__ COT, const float* __restrict__ U,     // values x n
    const int* __restrict__ G1, const int* __restrict__ G2,         // values x 8, -1 padded
    const int* __restrict__ NU,                                     // values x 2: units new
    const int* __restrict__ PERM, const int* __restrict__ GID,      // slot -> row, its group
    float* __restrict__ XT,                                         // values x n
    float* __restrict__ A1out, float* __restrict__ A2out,           // nodes x H (debug)
    int* __restrict__ NODE, int* __restrict__ OVF,                 // row -> node; redo row
    int n, int debug)
{
    extern __shared__ float sm[];                  // two staging buffers, then the tables
    unsigned* xbs = (unsigned*)(sm + 2 * BUF);     // RPB x 8: each row's values drawn so far
    int* gt = (int*)(xbs + RPB * 8);               // D x 10: each value's new units, both layers
    int* nut = gt + D * 10;                        // D x 2: how many
    int* rows = nut + D * 2;                       // RS: the block's rows (slot order)
    int* nd = rows + RS;                           // RS: each slot's node
    int* repS = nd + RS;                           // RPB: a slot of each node (its context)
    float* lg = (float*)(repS + RPB);              // RPB: each node's logit
    int* add1 = (int*)(lg + RPB);                  // RPB: whether each node drew a one
    int* ctl = add1 + RPB;                         // nodes, copies, overflow, pairs (from, to)
    float* scr = (float*)(ctl + 3 + 2 * RPB);      // 16 x 128: one node's registers in transit
    // Half warp r holds node r; the block's row slots are separate.
    const int tid = threadIdx.x, j = tid & 15, r = tid >> 4;
    const long base = (long)blockIdx.x * RS;
    for (int e = tid; e < D * 10; e += NT) {
        int v = e / 10, f = e - v * 10;
        gt[e] = f < 5 ? G1[v * 8 + f] : G2[v * 8 + f - 5];
    }
    for (int e = tid; e < D * 2; e += NT) nut[e] = NU[e];
    bool anylive = false;
    for (int sl = tid; sl < RS; sl += NT) {
        const long g = base + sl;
        rows[sl] = g < n ? PERM[g] : -1;
        anylive |= g < n && GID[g] >= 0;
    }
    if (j < 8) xbs[r * 8 + j] = 0u;
    if (tid == 0) {  // one node per context group in the block, numbered in slot order
        int m = 0;
        for (int s = 0; s < RS; ++s) {
            const long sl = base + s;
            const int g = sl < n ? GID[sl] : -1;
            nd[s] = -1;
            if (g < 0) continue;
            for (int s2 = 0; s2 < s; ++s2)
                if (GID[base + s2] == g) { nd[s] = nd[s2]; break; }
            if (nd[s] < 0) {
                if (m == RPB) { nd[s] = -2; continue; }  // no half warp left: redone below
                nd[s] = m; repS[m] = s; ++m;
            }
        }
        int ovf = 0;
        for (int s = 0; s < RS; ++s) ovf |= nd[s] == -2;
        ctl[0] = m;
        ctl[1] = 0;
        ctl[2] = ovf;
    }
    const int g1 = j >> 2, s1 = j & 3, g2 = j >> 1, h2 = j & 1;
    float A1[64], A2[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) { A1[i] = 0.0f; A2[i] = 0.0f; }
    if (!__syncthreads_or(anylive)) {
        for (int sl = tid; sl < RS; sl += NT)
            if (rows[sl] >= 0)
                for (int v = 0; v < D; ++v) XT[(long)v * n + rows[sl]] = 0.0f;
        return;
    }
    if (ctl[2]) {  // more contexts than half warps: version 9 does this block's rows
        for (int sl = tid; sl < RS; sl += NT)
            if (rows[sl] >= 0 && GID[base + sl] >= 0) OVF[rows[sl]] = 1;
            else if (rows[sl] >= 0)
                for (int v = 0; v < D; ++v) XT[(long)v * n + rows[sl]] = 0.0f;
        return;
    }
    STAGE(0, 0)
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    for (int v = 0; v < D; ++v) {
        const int nu1 = nut[2 * v], nu2 = nut[2 * v + 1];
        const int* gu = gt + v * 10;
        const float* W1s = sm + (v & 1) * BUF;
        const float* W2s = W1s + OFF2;
        const float* WOs = W1s + OFFO;
        const int nn = ctl[0];
        // This node's contexts: those of one of its rows (all the same, bit for bit).
        const float* CX = W1s + OFFC + (r < nn ? repS[r] : 0) * NCX;
        if (v + 1 < D) STAGE(v + 1, (v + 1) & 1)
        if ((r & ~1) < nn) {  // a warp with a node (its other half may hold none)
            // -- 1. first layer: thread (unit c, half) for j < 2 nu1 ---------------------------
            float part = 0.0f;
            if (j < 2 * nu1) {
                const int c = j >> 1, hf = j & 1;
                const int k0 = hf ? SPLIT : 0, k1 = hf ? v : min(v, SPLIT);
                const float* w = W1s + c * D;
                for (int wd = k0 >> 5; wd * 32 < k1; ++wd) {
                    unsigned bits = xbs[r * 8 + wd];
                    while (bits) {
                        int b = __ffs(bits) - 1;
                        bits &= bits - 1;
                        int k = wd * 32 + b;
                        if (k >= k0 && k < k1) part = fmaf(1.0f, w[k], part);
                    }
                }
            }
            const float other = __shfl_down_sync(FULL, part, 1, 16);
            float a1v = 0.0f;
            if (j < 2 * nu1 && !(j & 1)) {
                const int u = gu[j >> 1];
                a1v = gelu(((part + other) + W1s[OFFB + (j >> 1)]) + CX[j >> 1]);
            }
            for (int c = 0; c < nu1; ++c) {
                const float val = __shfl_sync(FULL, a1v, 2 * c, 16);
                const int u = gu[c];
                if (j == 4 * (u >> 8) + ((u >> 3) & 3)) {
                    const int idx = 8 * ((u & 255) >> 5) + (u & 7);
                    SETREG_A1
                }
            }
            // -- 2. second layer: 4 segments x 4 slices, each unit's sum passed along ------------
            // Every step unrolled (at most 5 units: 8 steps); lane q keeps unit q's sum.
            float acc = 0.0f, mine = 0.0f;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < nu2 + 3) {
                    const float in = __shfl_up_sync(FULL, acc, 4, 16);
                    const int q = t - g1;
                    float a = g1 == 0 ? 0.0f : in;
                    if (q >= 0 && q < nu2) {
                        const float* w = W2s + q * S2 + 256 * g1 + 8 * s1;
                        #pragma unroll
                        for (int c = 0; c < 64; c += 16) {  // 16 weights at a time, 4 to a load
                            float wv[16];
                            #pragma unroll
                            for (int i = 0; i < 16; i += 4) {
                                const int ii = c + i;
                                const float4 f = *(const float4*)(w + 32 * (ii >> 3) + (ii & 7));
                                wv[i] = f.x;
                                wv[i + 1] = f.y;
                                wv[i + 2] = f.z;
                                wv[i + 3] = f.w;
                            }
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) a = fmaf(A1[c + i], wv[i], a);
                        }
                    }
                    acc = a;
                    if (t >= 3) {
                        // Lanes 12 to 15 now hold unit (t - 3)'s four slice sums.
                        const float p0 = __shfl_sync(FULL, acc, 12, 16);
                        const float p1 = __shfl_sync(FULL, acc, 13, 16);
                        const float p2 = __shfl_sync(FULL, acc, 14, 16);
                        const float p3 = __shfl_sync(FULL, acc, 15, 16);
                        if (j == t - 3) mine = (p0 + p1) + (p2 + p3);
                    }
                }
            }
            // Each unit's activation on its own lane, all at once; then to the lane that keeps it.
            float a2v = 0.0f;
            if (j < nu2) a2v = gelu((mine + W1s[OFFB + 5 + j]) + CX[5 + j]);
            for (int q = 0; q < nu2; ++q) {
                const float val = __shfl_sync(FULL, a2v, q, 16);
                const int u = gu[5 + q];
                if (j == 2 * (u & 7) + ((u >> 3) >> 6)) {
                    const int idx = (u >> 3) & 63;
                    SETREG_A2
                }
            }
            // -- 3. output: lane g2, segments h2 = 0 then 1 ------ --------------------------------
            float o = 0.0f;
            for (int hs = 0; hs < 2; ++hs) {
                const float in = __shfl_up_sync(FULL, o, 1, 16);
                if (h2 == hs) {
                    float a = hs == 0 ? 0.0f : in;
                    const float* w = WOs + 136 * g2 + 68 * hs;  // WOT(8 * (64 hs + i) + g2)
                    #pragma unroll
                    for (int c = 0; c < 64; c += 16) {
                        float wv[16];
                        #pragma unroll
                        for (int i = 0; i < 16; i += 4) {
                            const float4 f = *(const float4*)(w + c + i);
                            wv[i] = f.x;
                            wv[i + 1] = f.y;
                            wv[i + 2] = f.z;
                            wv[i + 3] = f.w;
                        }
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) a = fmaf(A2[c + i], wv[i], a);
                    }
                    o = a;
                }
            }
            float G[8];
            #pragma unroll
            for (int g = 0; g < 8; ++g) G[g] = __shfl_sync(FULL, o, 2 * g + 1, 16);
            float q0 = G[0] + G[4], q1 = G[1] + G[5], q2 = G[2] + G[6], q3 = G[3] + G[7];
            q0 = q0 + q2;
            q1 = q1 + q3;
            const float m = q0 + q1;
            if (j == 0 && r < nn) lg[r] = ((m + W1s[OFFB + 10]) + CX[10]);
            __syncwarp();
        }
        __syncthreads();
        if (tid < 32) {  // each slot's draw against its node's logit, then the splits
            int jn[(RS + 31) / 32], x[(RS + 31) / 32];
            unsigned drew1[(RS + 31) / 32];
            #pragma unroll
            for (int ch = 0; ch < (RS + 31) / 32; ++ch) {
                const int sl = ch * 32 + tid;
                const int rw = sl < RS ? rows[sl] : -1;
                jn[ch] = sl < RS ? nd[sl] : -1;
                x[ch] = 0;
                if (jn[ch] >= 0)
                    x[ch] = W1s[OFFC + sl * NCX + 11] < 1.0f / (1.0f + expf(-lg[jn[ch]])) ? 1 : 0;
                if (rw >= 0) XT[(long)v * n + rw] = x[ch] ? 1.0f : 0.0f;
                drew1[ch] = __ballot_sync(FULL, jn[ch] >= 0 && x[ch]);
            }
            // A node whose rows drew both values splits: the ones move to a new node, numbered
            // in order of the old ones.
            int nnew = nn, c = 0, ovf = 0;
            for (int jj = 0; jj < nn; ++jj) {
                bool h0 = false, h1 = false;
                unsigned one[(RS + 31) / 32];
                #pragma unroll
                for (int ch = 0; ch < (RS + 31) / 32; ++ch) {
                    const unsigned on = __ballot_sync(FULL, jn[ch] == jj);
                    one[ch] = on & drew1[ch];
                    h1 |= one[ch] != 0u;
                    h0 |= (on & ~drew1[ch]) != 0u;
                }
                if (h0 && h1) {
                    if (nnew == RPB) {
                        ovf = 1;
                        break;
                    }
                    #pragma unroll
                    for (int ch = 0; ch < (RS + 31) / 32; ++ch)
                        if ((one[ch] >> tid) & 1u) jn[ch] = nnew;
                    if (tid == 0) {
                        repS[nnew] = repS[jj];
                        add1[nnew] = 1;
                        add1[jj] = 0;
                        ctl[3 + 2 * c] = jj;
                        ctl[4 + 2 * c] = nnew;
                    }
                    ++c;
                    ++nnew;
                } else if (tid == 0) {
                    add1[jj] = h1 ? 1 : 0;
                }
            }
            #pragma unroll
            for (int ch = 0; ch < (RS + 31) / 32; ++ch)
                if (ch * 32 + tid < RS) nd[ch * 32 + tid] = jn[ch];
            __syncwarp();
            if (tid == 0) {
                ctl[0] = nnew;
                ctl[1] = c;
                ctl[2] = ovf;
            }
        }
        __syncthreads();
        if (ctl[2]) {  // out of half warps: version 9 does this block's rows
            asm volatile("cp.async.wait_group 0;\n" ::);
            for (int sl = tid; sl < RS; sl += NT)
                if (rows[sl] >= 0 && GID[base + sl] >= 0) OVF[rows[sl]] = 1;
            return;
        }
        // The new nodes' copies of the old ones' state, one at a time.
        for (int p = 0; p < ctl[1]; ++p) {
            const int a = ctl[3 + 2 * p], b = ctl[4 + 2 * p];
            if (r == a) {
                #pragma unroll
                for (int i = 0; i < 64; ++i) {
                    scr[j * 128 + i] = A1[i];
                    scr[j * 128 + 64 + i] = A2[i];
                }
                if (j < 8) xbs[b * 8 + j] = xbs[a * 8 + j];
            }
            __syncthreads();
            if (r == b) {
                #pragma unroll
                for (int i = 0; i < 64; ++i) {
                    A1[i] = scr[j * 128 + i];
                    A2[i] = scr[j * 128 + 64 + i];
                }
            }
            __syncthreads();
        }
        if (tid < RPB && tid < ctl[0] && add1[tid]) xbs[tid * 8 + (v >> 5)] |= 1u << (v & 31);
        asm volatile("cp.async.wait_group 0;\n" ::);  // the next value's staging is in
        __syncthreads();
    }
    if (debug) {
        const long nodeid = (long)blockIdx.x * RPB + r;
        if (r < ctl[0]) {
            #pragma unroll
            for (int i = 0; i < 64; ++i) {
                A1out[nodeid * H + 256 * g1 + 32 * (i >> 3) + 8 * s1 + (i & 7)] = A1[i];
                A2out[nodeid * H + 8 * (64 * h2 + i) + g2] = A2[i];
            }
        }
        for (int sl = tid; sl < RS; sl += NT)
            if (rows[sl] >= 0) NODE[rows[sl]] = nd[sl] >= 0 ? blockIdx.x * RPB + nd[sl] : -1;
    }
}
"""
    )
    .replace("SETREG_A1", _setreg("A1", 64))
    .replace("SETREG_A2", _setreg("A2", 64))
)

_KERNEL: dict = {}
BUF = 5 * 240 + 5 * 1028 + 1088 + RS * 12 + 12
BUF += -BUF % 4
SMEM = (2 * BUF + RPB * 8 + 240 * 12 + 2 * RS + 3 * RPB + 3 + 2 * RPB + 16 * 128) * 4


def _kernel():
    if "k" not in _KERNEL:
        k = torch.cuda._compile_kernel(SRC, "sample10", nvcc_options=["--fmad=false"])
        k.set_shared_memory_config(SMEM)
        _KERNEL["k"] = k
    return _KERNEL["k"]


def supported(fm) -> bool:
    j = fm.joint
    return (
        j is not None
        and (fm.frame_size, j.l1.weight.shape[0]) == (240, 1024)
        and ORDERS[(240, 1024)] == (120, False, 8)
    )


@torch.no_grad()
def sample_kernel(fm, h: torch.Tensor, generator, repeat: int = 1, debug: bool = False, live=None):
    """``fm.sample_next(h, generator, repeat)`` computed by the kernel (as version 3's, with the
    same arguments and results)."""
    from grounding.models import sampler_kernel9 as k9

    kp = kernel_plan(fm)
    k = _kernel()
    NU = k9.plan_counts(kp)
    c1, c2, co = fm._contexts(h, repeat)
    n, d, H = c1.shape[0], fm.frame_size, c1.shape[1]
    dev = h.device
    C1T, C2T, COT = c1.T.contiguous(), c2.T.contiguous(), co.T.contiguous()
    U = torch.empty(d, n, device=dev)
    for v in range(d):  # one call per value, as the plain sampler draws
        U[v] = torch.rand(n, device=dev, generator=generator)
    # Context groups: contexts equal bit for bit. Given by the caller (``fm.sample_groups``, one
    # label per context; equal labels must mean bit-identical contexts), or found here.
    g = getattr(fm, "sample_groups", None)
    if g is None or len(g) != len(h):
        _, g = torch.unique(h.contiguous().view(torch.int32), dim=0, return_inverse=True)
    grow = g.repeat_interleave(repeat, 0).to(torch.int64)
    if live is not None:
        grow = torch.where(live.repeat_interleave(repeat, 0).bool(), grow, -1)
    # Rows whose frames are used first, by group (so blocks of unused rows finish at once).
    key = torch.where(grow < 0, torch.full_like(grow, 1 << 40), grow)
    order = torch.argsort(key, stable=True)
    nb = (n + RS - 1) // RS
    PERM = order.to(torch.int32).contiguous()
    GID = grow[order].to(torch.int32).contiguous()
    XT = torch.empty(d, n, device=dev)
    A1 = torch.zeros(nb * RPB, H, device=dev) if debug else XT
    A2 = torch.zeros(nb * RPB, H, device=dev) if debug else XT
    NODE = torch.full((n,), -1, dtype=torch.int32, device=dev)
    OVF = torch.zeros(n, dtype=torch.int32, device=dev)
    k(
        grid=(nb, 1, 1),
        block=(RPB * 16, 1, 1),
        args=[
            kp["W1"], kp["B1"], kp["W2"], kp["B2"], kp["WO"], kp["BO"],
            C1T, C2T, COT, U, kp["G1"], kp["G2"], NU, PERM, GID, XT, A1, A2, NODE, OVF,
            n, int(debug),
        ],
        shared_mem=SMEM,
    )  # fmt: skip
    # Rows of blocks that ran out of half warps, by version 9 (other rows untouched).
    F1 = torch.zeros(n, H, device=dev) if debug else None
    F2 = torch.zeros(n, H, device=dev) if debug else None
    k9.launch(kp, NU, C1T, C2T, COT, U, XT, OVF, F1, F2, write_dead=False)
    X = XT.T.contiguous()
    if not debug:
        return X

    def rows(A, F):  # each row's node's units (or version 9's); rows without either: zeros
        node = NODE.long()
        out = torch.where((node >= 0)[:, None], A[node.clamp(min=0)], torch.zeros_like(F))
        return torch.where((OVF > 0)[:, None], F, out)

    return X, rows(A1, F1), rows(A2, F2)
