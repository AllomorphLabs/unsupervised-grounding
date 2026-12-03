"""The split step's log-likelihood pass in the manner of FlashAttention (decision 49; experimental).

Each pass of the split step's EM computes, for every summary z_n and unit view k, the log term
t_nk = logp_k - 0.5 |za_n - ma_k|^2 (za = z A, ma_k = mean_k A), each summary's log-sum-exp over
the views, the responsibilities r_nk = exp(t_nk - lse_n), and their column sums and products with
the summaries (R_sum_k = sum_n r_nk, RZ_k = sum_n r_nk z_n). That is attention: the summaries are
queries, the views keys, with a bias per key (logp_k - 0.5 |ma_k|^2), and R_sum and RZ are sums
over queries of the attention weights. The stored version (``latent_rows``) writes the summaries x
views matrix and reads it several times, limited by memory traffic. Here it is never stored:

1. ``rows``: a block of 64 summaries streams over the views in tiles of 64, computing the tile's
   dot products on chip and keeping each row's running maximum and sum of exponentials (the
   online softmax), giving each summary's log-sum-exp;
2. ``cols``: a block of 64 views streams over the summaries in tiles of 64, recomputing the tile's
   log terms, turning them into responsibilities and accumulating R_sum and RZ in registers.

Every number is float32, with sums in other orders than the stored version: the same quantities
up to rounding, not bit for bit, so a method change (checked by ``scripts/diagnostics/
loglik_flash_check.py``). Summary dimension 64 only.
"""

from __future__ import annotations

import torch

SRC = r"""
#define INFINITY __int_as_float(0x7f800000)
#define DIM 64       // summary dimension
#define PAD 4        // shared-memory row padding (keeps rows 16-byte aligned)

// Pass 1. Block: 128 summaries (n0 ..), 256 threads as 16 x 16; thread (ty, tx) holds summaries
// ty*8 .. ty*8+7 and views tx*4 .. tx*4+3 of each tile of 64 views. Shared memory (dynamic):
// Zs[DIM][128 + PAD] (the summaries' za, by dimension), Ms[DIM][64 + PAD] (the tile's ma).
extern "C" __global__ void rows_pass(const float* __restrict__ ZA, const float* __restrict__ MAT,
                                     const float* __restrict__ bias, const float* __restrict__ hsq,
                                     float* __restrict__ pm, float* __restrict__ ps, int N,
                                     int K, int kc) {
    // (block y takes views [y kc, (y + 1) kc): each row's maximum and sum over them go to
    // pm[y][n], ps[y][n], combined afterwards)
    extern __shared__ float sm[];
    const int ZS = 128, MS = 64;  // (reads are conflict-free unpadded: 48 KB, two blocks an SM)
    const int kb = blockIdx.y * kc, ke = min(K, kb + kc);
    float* Zs = sm;
    float* Ms = sm + DIM * ZS;
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const int n0 = blockIdx.x * 128;
    for (int e = tid; e < 128 * DIM; e += 256) {
        int r = e / DIM, d = e % DIM;
        Zs[d * ZS + r] = (n0 + r < N) ? ZA[(long)(n0 + r) * DIM + d] : 0.0f;
    }
    float hs[8], m[8], s[8];
    for (int i = 0; i < 8; ++i) {
        int n = n0 + ty * 8 + i;
        hs[i] = n < N ? hsq[n] : 0.0f;
        m[i] = -INFINITY;
        s[i] = 0.0f;
    }
    for (int k0 = kb; k0 < ke; k0 += 64) {
        __syncthreads();
        for (int e = tid; e < 64 * DIM; e += 256) {  // (MAT: the views' ma by dimension)
            int d = e / 64, r = e % 64;
            Ms[d * MS + r] = (k0 + r < ke) ? MAT[(long)d * K + k0 + r] : 0.0f;
        }
        __syncthreads();
        float acc[8][4];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < DIM; ++d) {
            float4 a0 = *(const float4*)(Zs + d * ZS + ty * 8);
            float4 a1 = *(const float4*)(Zs + d * ZS + ty * 8 + 4);
            float4 b = *(const float4*)(Ms + d * MS + tx * 4);
            float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float bb[4] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], bb[j], acc[i][j]);
        }
        float bk[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = k0 + tx * 4 + j;
            bk[j] = k < ke ? bias[k] : -INFINITY;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float t[4], tm = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                t[j] = (bk[j] - hs[i]) + acc[i][j];
                tm = fmaxf(tm, t[j]);
            }
            float nm = fmaxf(m[i], tm);
            if (nm > -INFINITY) {
                float add = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) add += __expf(t[j] - nm);
                s[i] = s[i] * __expf(m[i] - nm) + add;
                m[i] = nm;
            }
        }
    }
    // combine the 16 threads (one half-warp) that share each summary
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float mm = m[i], ss = s[i];
        for (int off = 8; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, mm, off);
            float os = __shfl_xor_sync(0xffffffffu, ss, off);
            float nm = fmaxf(mm, om);
            ss = (nm > -INFINITY) ? ss * __expf(mm - nm) + os * __expf(om - nm) : 0.0f;
            mm = nm;
        }
        int n = n0 + ty * 8 + i;
        if (tx == 0 && n < N) {
            pm[(long)blockIdx.y * N + n] = mm;
            ps[(long)blockIdx.y * N + n] = ss;
        }
    }
}

// Pass 2. Block: 16 VT views (k0 ..), 256 threads as 16 x 16; thread (ty, tx) holds views
// ty*VT .. ty*VT+VT-1, and per tile of 64 summaries the log terms of summaries tx*4 .. tx*4+3 and
// RZ for dimensions tx*4 .. tx*4+3. Shared memory (dynamic): Ms[DIM][16 VT] (the views' ma), a
// region holding first Zs[DIM][64] (the tile's za) then Rs[16 VT][64 + PAD] (its
// responsibilities, by view), and Zr[64][DIM] (the tile's z). VT = 4 fits two blocks an SM.
template <int VT>
__device__ __forceinline__ void cols_body(const float* __restrict__ ZAT,
        const float* __restrict__ MAT, const float* __restrict__ Z,
        const float* __restrict__ bias, const float* __restrict__ hsq,
        const float* __restrict__ lse, float* __restrict__ rsum, float* __restrict__ rz,
        int N, int K) {
    extern __shared__ float sm[];
    const int VB = 16 * VT, MS = VB, ZS = 64, RS = 64 + PAD, ZR = DIM;
    float* Ms = sm;
    float* Zs = sm + DIM * MS;
    float* Rs = Zs;  // (reused once the tile's za is read)
    float* Zr = Zs + (VB * RS > DIM * ZS ? VB * RS : DIM * ZS);
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const int k0 = blockIdx.x * VB;
    for (int e = tid; e < VB * DIM; e += 256) {
        int d = e / VB, r = e % VB;
        Ms[d * MS + r] = (k0 + r < K) ? MAT[(long)d * K + k0 + r] : 0.0f;
    }
    float bv[VT], cs[VT], acc_rz[VT][4];
    #pragma unroll
    for (int i = 0; i < VT; ++i) {
        int k = k0 + ty * VT + i;
        bv[i] = k < K ? bias[k] : -INFINITY;
        cs[i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc_rz[i][j] = 0.0f;
    }
    // Each tile's za and z are fetched into registers one tile ahead (16 + 16 floats a thread), so
    // their global latency overlaps the tile before's arithmetic; then written to shared memory.
    float pza[16], pz[16];
    #pragma unroll
    for (int q = 0; q < 16; ++q) {
        int e = tid + q * 256, d = e / 64, r = e % 64, r2 = e / DIM, d2 = e % DIM;
        pza[q] = (r < N) ? ZAT[(long)d * N + r] : 0.0f;
        pz[q] = (r2 < N) ? Z[(long)r2 * DIM + d2] : 0.0f;
    }
    for (int n0 = 0; n0 < N; n0 += 64) {
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
            int e = tid + q * 256, d = e / 64, r = e % 64, r2 = e / DIM, d2 = e % DIM;
            Zs[d * ZS + r] = pza[q];
            Zr[r2 * ZR + d2] = pz[q];
        }
        __syncthreads();
        if (n0 + 64 < N) {
            const int n1 = n0 + 64;
            #pragma unroll
            for (int q = 0; q < 16; ++q) {
                int e = tid + q * 256, d = e / 64, r = e % 64, r2 = e / DIM, d2 = e % DIM;
                pza[q] = (n1 + r < N) ? ZAT[(long)d * N + n1 + r] : 0.0f;
                pz[q] = (n1 + r2 < N) ? Z[(long)(n1 + r2) * DIM + d2] : 0.0f;
            }
        }
        float acc[VT][4];
        #pragma unroll
        for (int i = 0; i < VT; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < DIM; ++d) {
            float a[VT];
            #pragma unroll
            for (int h = 0; h < VT; h += 4) {
                float4 a4 = *(const float4*)(Ms + d * MS + ty * VT + h);
                a[h] = a4.x; a[h + 1] = a4.y; a[h + 2] = a4.z; a[h + 3] = a4.w;
            }
            float4 b = *(const float4*)(Zs + d * ZS + tx * 4);
            float bb[4] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int i = 0; i < VT; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], bb[j], acc[i][j]);
        }
        float hn[4], ln[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int n = n0 + tx * 4 + j;
            hn[j] = n < N ? hsq[n] : 0.0f;
            ln[j] = n < N ? lse[n] : INFINITY;  // (no summary: weight exp(-inf) = 0)
        }
        __syncthreads();  // every thread has read the tile's za: its space now holds Rs
        #pragma unroll
        for (int i = 0; i < VT; ++i) {  // four consecutive summaries of one view: one store
            float4 w;
            w.x = __expf(((bv[i] - hn[0]) + acc[i][0]) - ln[0]);
            w.y = __expf(((bv[i] - hn[1]) + acc[i][1]) - ln[1]);
            w.z = __expf(((bv[i] - hn[2]) + acc[i][2]) - ln[2]);
            w.w = __expf(((bv[i] - hn[3]) + acc[i][3]) - ln[3]);
            *(float4*)(Rs + (ty * VT + i) * RS + tx * 4) = w;
        }
        __syncthreads();
        for (int q0 = 0; q0 < 64; q0 += 4) {
            float4 rr[VT];
            #pragma unroll
            for (int i = 0; i < VT; ++i) rr[i] = *(const float4*)(Rs + (ty * VT + i) * RS + q0);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float4 zq = *(const float4*)(Zr + (q0 + u) * ZR + tx * 4);
                float zz[4] = {zq.x, zq.y, zq.z, zq.w};
                #pragma unroll
                for (int i = 0; i < VT; ++i) {
                    float rq = u == 0 ? rr[i].x : u == 1 ? rr[i].y : u == 2 ? rr[i].z : rr[i].w;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc_rz[i][j] = fmaf(rq, zz[j], acc_rz[i][j]);
                    cs[i] += rq;
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < VT; ++i) {
        int k = k0 + ty * VT + i;
        if (k >= K) continue;
        *(float4*)(rz + (long)k * DIM + tx * 4) =
            make_float4(acc_rz[i][0], acc_rz[i][1], acc_rz[i][2], acc_rz[i][3]);
        if (tx == 0) rsum[k] = cs[i];
    }
}

#define COLS_ARGS const float* __restrict__ ZAT, const float* __restrict__ MAT, \
    const float* __restrict__ Z, const float* __restrict__ bias, const float* __restrict__ hsq, \
    const float* __restrict__ lse, float* __restrict__ rsum, float* __restrict__ rz, int N, int K
extern "C" __global__ void cols_pass8(COLS_ARGS) {
    cols_body<8>(ZAT, MAT, Z, bias, hsq, lse, rsum, rz, N, K);
}
extern "C" __global__ void cols_pass4(COLS_ARGS) {
    cols_body<4>(ZAT, MAT, Z, bias, hsq, lse, rsum, rz, N, K);
}
"""

ROWS_SMEM = (64 * 128 + 64 * 64) * 4
VT = 8  # views a thread in the column pass (4: two blocks an SM; 8: one)


def _cols_smem(vt: int) -> int:
    vb = 16 * vt
    return (64 * vb + max(vb * (64 + 4), 64 * 64) + 64 * 64) * 4


COLS_SMEM = _cols_smem(VT)

_K: dict = {}


def _kernels() -> dict:
    if not _K:
        _K["rows"] = torch.cuda._compile_kernel(SRC, "rows_pass")
        _K["rows"].set_shared_memory_config(ROWS_SMEM)
        _K["cols"] = torch.cuda._compile_kernel(SRC, f"cols_pass{VT}")
        _K["cols"].set_shared_memory_config(COLS_SMEM)
    return _K


def loglik_flash(z, views, logp, g):
    """``latent._loglik`` at temperature 1: the mean log-likelihood, R_sum and RZ, without
    storing the summaries x views matrix (up to rounding)."""
    k = _kernels()
    N, K = len(z), len(views)
    MA = (g.mean(views) @ g.A).contiguous()
    ZA = (z @ g.A).contiguous()
    bias = (logp - 0.5 * (MA * MA).sum(1)).contiguous()
    hsq = (0.5 * (ZA * ZA).sum(1)).contiguous()
    MAT = MA.T.contiguous()  # by dimension: tiles then load as straight, coalesced copies
    # Views split across blocks too, so there are enough blocks to fill the GPU (about 8 waves).
    nb = (N + 127) // 128
    S = max(1, min((K + 63) // 64, -(-8 * 92 // nb)))
    kc = -(-K // S // 64) * 64
    S = -(-K // kc)
    pm = torch.empty(S, N, device=z.device)
    ps = torch.empty(S, N, device=z.device)
    k["rows"](
        grid=(nb, S, 1),
        block=(16, 16, 1),
        args=[ZA, MAT, bias, hsq, pm, ps, N, K, kc],
        shared_mem=ROWS_SMEM,
    )
    mx = pm.amax(0)
    lse = (mx + torch.log((ps * torch.exp(pm - mx)).sum(0))).contiguous()
    rsum = torch.empty(K, device=z.device)
    rz = torch.empty(K, 64, device=z.device)
    k["cols"](
        grid=((K + 16 * VT - 1) // (16 * VT), 1, 1),
        block=(16, 16, 1),
        args=[ZA.T.contiguous(), MAT, z.contiguous(), bias, hsq, lse, rsum, rz, N, K],
        shared_mem=COLS_SMEM,
    )
    ll = lse + g.norm
    return float(ll.double().sum()) / N, rsum, rz
