"""The joint frame sampler with every row's hidden units on chip (decision 32).

Versions 5 and 6 keep each row's 2 x 1,024 hidden units in GPU memory and reread them at each of
the 240 frame values: about 8 GB a call, at the card's memory bandwidth. Here they never leave the
chip. Each row is handled by one warp: its first-layer units in shared memory, its second-layer
units in the warp's registers (32 a thread). Each value's weights (its new units' rows and its
output row), and each row's context values and uniform draw, are copied into shared memory while
the value before is computed, once per block of rows.

Every sum is still one running fused multiply-add chain in the library's order (grid video's
orders, ``sampler_kernel.ORDERS``):

* First layer (unit u, first computed at value v): the row's ones before v, in order, in the
  frame's two halves (split at 120), then ``(half0 + half1)``; ``gelu((m + b) + c)``.
* Second layer: 4 slices (term k to slice (k >> 3) & 3), each one running sum over its terms in
  order, then ``(s0 + s1) + (s2 + s3)``. Lane (unit q, slice s) runs one whole sum.
* Output: 8 lanes (term k to lane k % 8), each one running sum in order, then combined by halving.
  Thread (lane g, segment h) holds the lane's terms with k / 8 in [32 h, 32 h + 32); the running
  sum is handed from one segment's thread to the next, so the order of its terms is unchanged.

A unit's terms are those already computed (its mask). Units not yet computed hold exactly +0, and
``fmaf(+0, w, s)`` is ``s`` for any finite weight (a running sum is never -0), as the library's
masked terms (zero weights) leave its sums unchanged; so the second layer visits only the runs of
8 terms that hold a computed unit, and the output layer visits every term.
Every sample and hidden unit is meant to be the plain sampler's bit for bit
(``scripts/diagnostics/sampler_kernel_exact.py``).
"""

from __future__ import annotations

import torch

from grounding.models.sampler_kernel import ORDERS, kernel_plan

RPB = 16  # rows (warps) per block


def _setreg(name: str, n: int) -> str:
    cases = " ".join(f"case {i}: {name}[{i}] = val; break;" for i in range(n))
    return f"switch (idx) {{ {cases} }}"


SRC = (
    r"""
#define H 1024
#define D 240
#define SPLIT 120
#define RPB """
    + str(RPB)
    + r"""
#define NT (RPB * 32)
#define S2 1028   // 16-byte rows; each quarter-warp's wide loads on distinct banks
// The output row by lane: lane g's terms k = 8 (32 h + i) + g at g * 144 + h * 36 + i.
#define WOT(k) (((k) & 7) * 144 + (((k) >> 8) & 3) * 36 + (((k) >> 3) & 31))
#define WOSZ 1152
#define OFF2 (5 * D)
#define OFFO OFF2  // (second-layer rows are read through the cache)
#define OFFC (OFFO + WOSZ)
#define NCX 12
#define OFFB (OFFC + RPB * NCX)  // the value's biases: B1 x 5, B2 x 5, BO
#define OFFM (OFFB + 12)         // per slice, which runs of 8 terms hold a computed unit
#define BUF (OFFM + 4 + ((OFFM + 4) & 3 ? 4 - ((OFFM + 4) & 3) : 0))  // 16-byte multiple
#define A1S 1028                 // a row's first-layer units in shared memory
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
// every row; per row, the contexts of the value's new units, the output's context and the row's
// uniform draw; the biases; and each slice's runs of terms to visit.
#define STAGE(vn, b)                                                                          \
    {                                                                                         \
        const int na_ = NU[2 * (vn)], nb_ = NU[2 * (vn) + 1];                                 \
        float* buf_ = sm + (b) * BUF;                                                         \
        const int* g1u = G1 + (vn) * 8;                                                       \
        const int* g2u = G2 + (vn) * 8;                                                       \
        for (int e = tid; e < na_ * (D / 4); e += NT) {                                       \
            int c = e / (D / 4), k = 4 * (e - c * (D / 4));                                   \
            cpa16(buf_ + c * D + k, W1 + (long)g1u[c] * D + k);                               \
        }                                                                                     \
        for (int e = tid; e < H; e += NT) cpa(buf_ + OFFO + WOT(e), WO + (long)(vn) * H + e); \
        for (int e = tid; e < RPB * NCX; e += NT) {                                           \
            int rr = e / NCX, f = e - rr * NCX, rw = rows[rr];                                \
            const float* src = nullptr;                                                       \
            if (rw >= 0) {                                                                    \
                if (f < 5) { if (f < na_) src = C1T + (long)g1u[f] * n + rw; }                \
                else if (f < 10) { if (f - 5 < nb_) src = C2T + (long)g2u[f - 5] * n + rw; }  \
                else if (f == 10) src = COT + (long)(vn) * n + rw;                            \
                else src = U + (long)(vn) * n + rw;                                           \
            }                                                                                 \
            if (src) cpa(buf_ + OFFC + e, src);                                               \
        }                                                                                     \
        if (tid < 11) {                                                                       \
            const float* src = nullptr;                                                       \
            if (tid < 5) { if (tid < na_) src = B1 + g1u[tid]; }                              \
            else if (tid < 10) { if (tid - 5 < nb_) src = B2 + g2u[tid - 5]; }                \
            else src = BO + (vn);                                                             \
            if (src) cpa(buf_ + OFFB + tid, src);                                             \
        }                                                                                     \
        if (tid >= 32 && tid < 36) {                                                          \
            const int sl = tid - 32;                                                          \
            unsigned mk = 0u;                                                                 \
            for (int m = 0; m < 32; ++m) {                                                    \
                const int k0 = 32 * m + 8 * sl, a = k0 % 240, z = (k0 + 7) % 240;             \
                if (a <= (vn) || z <= (vn) || a > z) mk |= 1u << m;                           \
            }                                                                                 \
            ((unsigned*)(buf_ + OFFM))[sl] = mk;                                              \
        }                                                                                     \
        asm volatile("cp.async.commit_group;\n" ::);                                          \
    }

extern "C" __global__ void __launch_bounds__(NT, 1) sample8(
    const float* __restrict__ W1, const float* __restrict__ B1,
    const float* __restrict__ W2, const float* __restrict__ B2,
    const float* __restrict__ WO, const float* __restrict__ BO,
    const float* __restrict__ C1T, const float* __restrict__ C2T,   // units x n
    const float* __restrict__ COT, const float* __restrict__ U,     // values x n
    const int* __restrict__ G1, const int* __restrict__ G2,         // values x 8, -1 padded
    const int* __restrict__ NU,                                     // values x 2: units new
    const int* __restrict__ PERM, const int* __restrict__ LIVE,     // slot -> row; per row
    float* __restrict__ XT,                                         // values x n
    float* __restrict__ A1out, float* __restrict__ A2out,           // rows x H (debug)
    int n, int use_live, int debug)
{
    extern __shared__ float sm[];                  // two staging buffers, then each row's state
    float* a1s = sm + 2 * BUF;                     // RPB x A1S: first-layer units
    unsigned* xbs = (unsigned*)(a1s + RPB * A1S);  // RPB x 8: each row's values drawn so far
    int* rows = (int*)(xbs + RPB * 8);             // RPB: the block's rows
    const int tid = threadIdx.x, j = tid & 31, r = tid >> 5;
    const int slot = blockIdx.x * RPB + r;
    const int row = slot < n ? PERM[slot] : -1;
    const bool alive = row >= 0 && !(use_live && !LIVE[row]);
    float* a1r = a1s + r * A1S;
    for (int i = j; i < A1S; i += 32) a1r[i] = 0.0f;
    if (j == 0) rows[r] = row;
    if (j < 8) xbs[r * 8 + j] = 0u;
    const int g2 = j >> 2, h2 = j & 3;             // output: lane group, segment
    const int q2 = j >> 2, s2 = j & 3;             // second layer: unit, slice
    float A2[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) A2[i] = 0.0f;
    if (!__syncthreads_or(alive)) {
        for (int v = 0; v < D; ++v)
            if (j == 0 && row >= 0) XT[(long)v * n + row] = 0.0f;
        return;
    }
    STAGE(0, 0)
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    for (int v = 0; v < D; ++v) {
        const int nu1 = NU[2 * v], nu2 = NU[2 * v + 1];
        const float* W1s = sm + (v & 1) * BUF;
        const float* WOs = W1s + OFFO;
        const float* CX = W1s + OFFC + r * NCX;  // this row's contexts and draw
        if (v + 1 < D) STAGE(v + 1, (v + 1) & 1)
        if (alive) {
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
            const float other = __shfl_down_sync(FULL, part, 1);
            if (j < 2 * nu1 && !(j & 1)) {
                const int u = G1[v * 8 + (j >> 1)];
                a1r[u] = gelu(((part + other) + W1s[OFFB + (j >> 1)]) + CX[j >> 1]);
            }
            __syncwarp();
            // -- 2. second layer: lane (unit q2, slice s2) runs the whole sum ------------------
            float acc = 0.0f;
            if (q2 < nu2) {
                unsigned mk = ((const unsigned*)(W1s + OFFM))[s2];
                const float* w = W2 + (long)G2[v * 8 + q2] * H + 8 * s2;
                const float* a = a1r + 8 * s2;
                // The next run's loads are issued before this run's multiply-adds.
                if (mk) {
                    int m = __ffs(mk) - 1;
                    mk &= mk - 1;
                    float4 x0 = *(const float4*)(a + 32 * m);
                    float4 x1 = *(const float4*)(a + 32 * m + 4);
                    float4 w0 = __ldg((const float4*)(w + 32 * m));
                    float4 w1 = __ldg((const float4*)(w + 32 * m + 4));
                    while (true) {
                        const bool more = mk != 0u;
                        float4 y0, y1, u0, u1;
                        if (more) {
                            const int mn = __ffs(mk) - 1;
                            mk &= mk - 1;
                            y0 = *(const float4*)(a + 32 * mn);
                            y1 = *(const float4*)(a + 32 * mn + 4);
                            u0 = __ldg((const float4*)(w + 32 * mn));
                            u1 = __ldg((const float4*)(w + 32 * mn + 4));
                        }
                        acc = fmaf(x0.x, w0.x, acc);
                        acc = fmaf(x0.y, w0.y, acc);
                        acc = fmaf(x0.z, w0.z, acc);
                        acc = fmaf(x0.w, w0.w, acc);
                        acc = fmaf(x1.x, w1.x, acc);
                        acc = fmaf(x1.y, w1.y, acc);
                        acc = fmaf(x1.z, w1.z, acc);
                        acc = fmaf(x1.w, w1.w, acc);
                        if (!more) break;
                        x0 = y0;
                        x1 = y1;
                        w0 = u0;
                        w1 = u1;
                    }
                }
            }
            // Lane 4 q holds unit q's slice sums from lanes 4 q .. 4 q + 3.
            const float p1 = __shfl_down_sync(FULL, acc, 1);
            const float p2 = __shfl_down_sync(FULL, acc, 2);
            const float p3 = __shfl_down_sync(FULL, acc, 3);
            float a2v = 0.0f;
            if (s2 == 0 && q2 < nu2)
                a2v = gelu((((acc + p1) + (p2 + p3)) + W1s[OFFB + 5 + q2]) + CX[5 + q2]);
            for (int q = 0; q < nu2; ++q) {
                const float val = __shfl_sync(FULL, a2v, 4 * q);
                const int u = G2[v * 8 + q];
                if (j == 4 * (u & 7) + ((u >> 3) >> 5)) {
                    const int idx = (u >> 3) & 31;
                    SETREG_A2
                }
            }
            // -- 3. output: lane g2, segments h2 = 0 to 3 in turn --------------------------------
            float o = 0.0f;
            for (int hs = 0; hs < 4; ++hs) {
                const float in = __shfl_up_sync(FULL, o, 1);
                if (h2 == hs) {
                    float a = hs == 0 ? 0.0f : in;
                    const float* w = WOs + 144 * g2 + 36 * hs;  // WOT(8 * (32 hs + i) + g2)
                    float wv[32];
                    #pragma unroll
                    for (int i = 0; i < 32; i += 4) {
                        const float4 f = *(const float4*)(w + i);
                        wv[i] = f.x;
                        wv[i + 1] = f.y;
                        wv[i + 2] = f.z;
                        wv[i + 3] = f.w;
                    }
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) a = fmaf(A2[i], wv[i], a);
                    o = a;
                }
            }
            float G[8];
            #pragma unroll
            for (int g = 0; g < 8; ++g) G[g] = __shfl_sync(FULL, o, 4 * g + 3);
            float q0 = G[0] + G[4], q1 = G[1] + G[5], q2_ = G[2] + G[6], q3 = G[3] + G[7];
            q0 = q0 + q2_;
            q1 = q1 + q3;
            const float m = q0 + q1;
            const float l = ((m + W1s[OFFB + 10]) + CX[10]);
            const bool x = CX[11] < 1.0f / (1.0f + expf(-l));
            if (j == 0) {
                if (x) xbs[r * 8 + (v >> 5)] |= 1u << (v & 31);
                XT[(long)v * n + row] = x ? 1.0f : 0.0f;
            }
            __syncwarp();
        } else if (j == 0 && row >= 0) {
            XT[(long)v * n + row] = 0.0f;
        }
        asm volatile("cp.async.wait_group 0;\n" ::);  // the next value's staging is in
        __syncthreads();
    }
    if (debug && row >= 0) {
        for (int i = j; i < H; i += 32) A1out[(long)row * H + i] = a1r[i];
        #pragma unroll
        for (int i = 0; i < 32; ++i) A2out[(long)row * H + 8 * (32 * h2 + i) + g2] = A2[i];
    }
}
"""
).replace("SETREG_A2", _setreg("A2", 32))

_KERNEL: dict = {}
BUF = 5 * 240 + 1152 + RPB * 12 + 12 + 4
BUF += -BUF % 4
SMEM = (2 * BUF + RPB * 1028 + RPB * 8 + RPB) * 4  # staging buffers and each row's state, bytes


def _kernel():
    if "k" not in _KERNEL:
        k = torch.cuda._compile_kernel(SRC, "sample8", nvcc_options=["--fmad=false"])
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
    kp = kernel_plan(fm)
    k = _kernel()
    NU = (kp["G1"] >= 0).sum(1, dtype=torch.int32)
    NU = torch.stack([NU, (kp["G2"] >= 0).sum(1, dtype=torch.int32)], 1).contiguous()
    c1, c2, co = fm._contexts(h, repeat)
    n, d, H = c1.shape[0], fm.frame_size, c1.shape[1]
    dev = h.device
    C1T, C2T, COT = c1.T.contiguous(), c2.T.contiguous(), co.T.contiguous()
    U = torch.empty(d, n, device=dev)
    for v in range(d):  # one call per value, as the plain sampler draws
        U[v] = torch.rand(n, device=dev, generator=generator)
    if live is None:
        L, use, PERM = kp["G1"], 0, torch.arange(n, dtype=torch.int32, device=dev)
    else:
        lr = live.to(torch.int32).repeat_interleave(repeat, 0).contiguous()
        # Rows whose frames are used first, so blocks of unused rows finish at once.
        PERM = torch.argsort(1 - lr, stable=True).to(torch.int32)
        L, use = lr, 1
    XT = torch.empty(d, n, device=dev)
    A1 = torch.zeros(n, H, device=dev) if debug else XT
    A2 = torch.zeros(n, H, device=dev) if debug else XT
    k(
        grid=((n + RPB - 1) // RPB, 1, 1),
        block=(RPB * 32, 1, 1),
        args=[
            kp["W1"], kp["B1"], kp["W2"], kp["B2"], kp["WO"], kp["BO"],
            C1T, C2T, COT, U, kp["G1"], kp["G2"], NU, PERM, L, XT, A1, A2, n, use, int(debug),
        ],
        shared_mem=SMEM,
    )  # fmt: skip
    X = XT.T.contiguous()
    return (X, A1, A2) if debug else X
