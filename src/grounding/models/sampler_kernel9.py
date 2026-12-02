"""The joint frame sampler with every row's hidden units on chip, two rows a warp (decision 32).

As version 8 (``sampler_kernel8``), each row's 2 x 1,024 hidden units never leave the chip, and
each value's weights and each row's contexts are copied into shared memory while the value before
is computed. Here each row is handled by half a warp (16 threads, each holding 64 first-layer and
64 second-layer units in registers), so one instruction stream serves two rows, and each running
sum is handed along 4 segments instead of 8.

Every sum is still one running fused multiply-add chain in the library's order (grid video's
orders, ``sampler_kernel.ORDERS``):

* First layer (unit u, first computed at value v): the row's ones before v, in order, in the
  frame's two halves (split at 120), then ``(half0 + half1)``; ``gelu((m + b) + c)``.
* Second layer: 4 slices (term k to slice (k >> 3) & 3), each one running sum over its terms in
  order, then ``(s0 + s1) + (s2 + s3)``. Thread (segment g, slice s) holds the slice's terms in
  [256 g, 256 g + 256), and the 4 segments pass each unit's sum along, pipelined over the units.
* Output: 8 lanes (term k to lane k % 8), each one running sum in order, then combined by halving.
  Thread (lane g, segment h) holds the lane's terms with k / 8 in [64 h, 64 h + 64).

A unit's terms are those already computed (its mask). Units not yet computed hold exactly +0, and
``fmaf(+0, w, s)`` is ``s`` for any finite weight (a running sum is never -0), as the library's
masked terms (zero weights) leave its sums unchanged; so every term is added.
Every sample and hidden unit is meant to be the plain sampler's bit for bit
(``scripts/diagnostics/sampler_kernel_exact.py``).
"""

from __future__ import annotations

import torch

from grounding.models.sampler_kernel import ORDERS, kernel_plan

RPB = 24  # rows per block, two to a warp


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
#define S2 1028   // 16-byte rows; each quarter-warp's wide loads on distinct banks
// The output row by lane: lane g's terms k = 8 (64 h + i) + g at g * 136 + h * 68 + i.
#define WOT(k) (((k) & 7) * 136 + (((k) >> 9) & 1) * 68 + (((k) >> 3) & 63))
#define WOSZ 1088
#define OFF2 (5 * D)
#define OFFO (OFF2 + 5 * S2)
#define OFFC (OFFO + WOSZ)
#define NCX 12
#define OFFB (OFFC + RPB * NCX)  // the value's biases: B1 x 5, B2 x 5, BO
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
        for (int e = tid; e < RPB * NCX; e += NT) {                                           \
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

extern "C" __global__ void __launch_bounds__(NT, 1) sample9(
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
    int n, int use_live, int debug, int write_dead)
{
    extern __shared__ float sm[];                  // two staging buffers, then the tables
    unsigned* xbs = (unsigned*)(sm + 2 * BUF);     // RPB x 8: each row's values drawn so far
    int* gt = (int*)(xbs + RPB * 8);               // D x 10: each value's new units, both layers
    int* nut = gt + D * 10;                        // D x 2: how many
    int* rows = nut + D * 2;                       // RPB: the block's rows
    const int tid = threadIdx.x, j = tid & 15, r = tid >> 4;
    const int slot = blockIdx.x * RPB + r;
    const int row = slot < n ? PERM[slot] : -1;
    const bool alive = row >= 0 && !(use_live && !LIVE[row]);
    for (int e = tid; e < D * 10; e += NT) {
        int v = e / 10, f = e - v * 10;
        gt[e] = f < 5 ? G1[v * 8 + f] : G2[v * 8 + f - 5];
    }
    for (int e = tid; e < D * 2; e += NT) nut[e] = NU[e];
    if (j == 0) rows[r] = row;
    if (j < 8) xbs[r * 8 + j] = 0u;
    const int g1 = j >> 2, s1 = j & 3, g2 = j >> 1, h2 = j & 1;
    float A1[64], A2[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) { A1[i] = 0.0f; A2[i] = 0.0f; }
    if (!__syncthreads_or(alive)) {
        for (int v = 0; v < D; ++v)
            if (write_dead && j == 0 && row >= 0) XT[(long)v * n + row] = 0.0f;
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
        const float* CX = W1s + OFFC + r * NCX;  // this row's contexts and draw
        if (v + 1 < D) STAGE(v + 1, (v + 1) & 1)
        {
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
            const float l = ((m + W1s[OFFB + 10]) + CX[10]);
            const bool x = CX[11] < 1.0f / (1.0f + expf(-l));
            if (j == 0 && alive) {
                if (x) xbs[r * 8 + (v >> 5)] |= 1u << (v & 31);
                XT[(long)v * n + row] = x ? 1.0f : 0.0f;
            } else if (write_dead && j == 0 && row >= 0) {
                XT[(long)v * n + row] = 0.0f;
            }
            __syncwarp();
        }
        asm volatile("cp.async.wait_group 0;\n" ::);  // the next value's staging is in
        __syncthreads();
    }
    if (debug && row >= 0) {
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            A1out[(long)row * H + 256 * g1 + 32 * (i >> 3) + 8 * s1 + (i & 7)] = A1[i];
            A2out[(long)row * H + 8 * (64 * h2 + i) + g2] = A2[i];
        }
    }
}
"""
    )
    .replace("SETREG_A1", _setreg("A1", 64))
    .replace("SETREG_A2", _setreg("A2", 64))
)

_KERNEL: dict = {}
BUF = 5 * 240 + 5 * 1028 + 1088 + RPB * 12 + 12
BUF += -BUF % 4
SMEM = (2 * BUF + RPB * 8 + 240 * 12 + RPB) * 4  # staging buffers and tables, in bytes


def _kernel():
    if "k" not in _KERNEL:
        k = torch.cuda._compile_kernel(SRC, "sample9", nvcc_options=["--fmad=false"])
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


def plan_counts(kp) -> torch.Tensor:
    """Each value's number of new units in both layers (values x 2)."""
    nu = (kp["G1"] >= 0).sum(1, dtype=torch.int32)
    return torch.stack([nu, (kp["G2"] >= 0).sum(1, dtype=torch.int32)], 1).contiguous()


def launch(kp, NU, C1T, C2T, COT, U, XT, live=None, A1=None, A2=None, write_dead=True):
    """The kernel over every row (``live``: per row, whether its frame is used), from the
    contexts' projections (units x rows) and the draws (values x rows). With ``write_dead`` off,
    rows not live are left as they are in ``XT``: version 10 uses this to redo some rows only."""
    d, n = U.shape
    dev = U.device
    if live is None:
        L, use, PERM = kp["G1"], 0, torch.arange(n, dtype=torch.int32, device=dev)
    else:
        L = live.to(torch.int32).contiguous()
        # Rows whose frames are used first, so blocks of unused rows finish at once.
        PERM = torch.argsort(1 - L, stable=True).to(torch.int32)
        use = 1
    debug = A1 is not None
    _kernel()(
        grid=((n + RPB - 1) // RPB, 1, 1),
        block=(RPB * 16, 1, 1),
        args=[
            kp["W1"], kp["B1"], kp["W2"], kp["B2"], kp["WO"], kp["BO"],
            C1T, C2T, COT, U, kp["G1"], kp["G2"], NU, PERM, L, XT,
            A1 if debug else XT, A2 if debug else XT, n, use, int(debug), int(write_dead),
        ],
        shared_mem=SMEM,
    )  # fmt: skip


@torch.no_grad()
def sample_kernel(fm, h: torch.Tensor, generator, repeat: int = 1, debug: bool = False, live=None):
    """``fm.sample_next(h, generator, repeat)`` computed by the kernel (as version 3's, with the
    same arguments and results)."""
    kp = kernel_plan(fm)
    c1, c2, co = fm._contexts(h, repeat)
    n, d, H = c1.shape[0], fm.frame_size, c1.shape[1]
    dev = h.device
    C1T, C2T, COT = c1.T.contiguous(), c2.T.contiguous(), co.T.contiguous()
    U = torch.empty(d, n, device=dev)
    for v in range(d):  # one call per value, as the plain sampler draws
        U[v] = torch.rand(n, device=dev, generator=generator)
    lr = None if live is None else live.repeat_interleave(repeat, 0)
    XT = torch.empty(d, n, device=dev)
    A1 = torch.zeros(n, H, device=dev) if debug else None
    A2 = torch.zeros(n, H, device=dev) if debug else None
    launch(kp, plan_counts(kp), C1T, C2T, COT, U, XT, lr, A1, A2)
    X = XT.T.contiguous()
    return (X, A1, A2) if debug else X
